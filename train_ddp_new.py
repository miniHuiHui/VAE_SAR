import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from datetime import datetime, timedelta
from models.vae_model_new import SAR_EO_VAE
from models.classifier_new import ImageClassifier
from losses import FocalLoss
from data.dataset import create_dataloaders
import socket
import time


def setup(rank, world_size):
    """设置分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # 使用 NCCL 后端
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(seconds=300))


def cleanup():
    """清理分布式环境"""
    dist.destroy_process_group()


def train_epoch(rank, model, classifier, train_loader, criterion, optimizer, device, epoch, world_size):
    """训练一个epoch：EO Encoder + SAR Encoder + Contrastive Loss"""
    model.train()
    classifier.train()
    
    # 设置 epoch 用于分布式采样
    train_loader.sampler.set_epoch(epoch)
    
    total_loss = 0
    total_recon_loss = 0
    total_cls_loss = 0
    total_contrastive_loss = 0
    
    for batch_idx, batch in enumerate(train_loader):
        eo = batch['eo'].to(device, non_blocking=True)
        sar = batch['sar'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        is_ood = batch['is_ood'].to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # ===== 新架构：两个Encoder + Contrastive Loss =====
        
        # 1. EO Encoder -> Latent -> Decoder -> 重建EO (VAE reconstruction)
        eo_recon, eo_latent = model(eo_images=eo, return_latent=True)
        recon_loss = F.l1_loss(eo_recon, eo)
        
        # 2. SAR Encoder -> Latent (用于对比学习和分类)
        sar_latent = model.module.encode_sar(sar)
        
        # 3. Balanced Contrastive Loss: 让EO和SAR的latent接近
        eo_latent_norm = F.normalize(eo_latent, dim=1)
        sar_latent_norm = F.normalize(sar_latent, dim=1)
        
        # 计算相似度矩阵
        similarity = torch.matmul(eo_latent_norm, sar_latent_norm.T)
        labels_for_contrastive = torch.arange(eo.size(0), device=device)
        contrastive_loss = F.cross_entropy(similarity * 10, labels_for_contrastive)
        
        # 4. 用SAR的latent解码并进行分类
        eo_recon_from_sar = model.module.decode(sar_latent)
        logits, energy = classifier(eo_images=eo_recon_from_sar, return_ood_score=False)
        cls_loss = criterion(logits, labels)
        
        # 联合损失 - 调整权重
        loss = 0.2 * recon_loss + 0.3 * cls_loss + 1.0 * contrastive_loss
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录损失
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_cls_loss += cls_loss.item()
        total_contrastive_loss += contrastive_loss.item()
        
        # 主进程打印
        if rank == 0 and batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, Cls: {cls_loss.item():.4f}, Recon: {recon_loss.item():.4f}, Contrastive: {contrastive_loss.item():.4f}")
    
    n_batches = len(train_loader)
    
    # 聚合所有进程的损失
    total_loss_tensor = torch.tensor(total_loss / n_batches, device=device)
    total_recon_tensor = torch.tensor(total_recon_loss / n_batches, device=device)
    total_cls_tensor = torch.tensor(total_cls_loss / n_batches, device=device)
    total_cont_tensor = torch.tensor(total_contrastive_loss / n_batches, device=device)
    
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_recon_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_cls_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_cont_tensor, op=dist.ReduceOp.SUM)
    
    return {
        'loss': total_loss_tensor.item() / world_size,
        'recon_loss': total_recon_tensor.item() / world_size,
        'cls_loss': total_cls_tensor.item() / world_size,
        'contrastive_loss': total_cont_tensor.item() / world_size
    }


def validate(rank, model, classifier, val_loader, criterion, device):
    """验证模型"""
    if rank == 0:
        torch.cuda.empty_cache()
    
    model.eval()
    classifier.eval()
    
    total_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            sar = batch['sar'].to(device)
            labels = batch['label'].to(device)
            
            eo_recon = model(sar_images=sar)
            logits, energy = classifier(eo_images=eo_recon, return_ood_score=False)
            
            preds = logits.argmax(dim=1)
            id_mask = labels != -1
            if id_mask.sum() > 0:
                id_preds = preds[id_mask]
                id_labels = labels[id_mask]
                correct = (id_preds == id_labels).sum().item()
                total_correct += correct
                total_samples += id_mask.sum().item()
    
    # 聚合结果
    total_correct_tensor = torch.tensor(total_correct, device=device)
    total_samples_tensor = torch.tensor(total_samples, device=device)
    
    dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
    
    accuracy = total_correct_tensor.item() / total_samples_tensor.item() if total_samples_tensor.item() > 0 else 0
    
    return {'accuracy': accuracy}


def main():
    # 使用 torchrun 时不需要 argparse 解析 local_rank
    # 从环境变量获取 rank 和 world_size
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = local_rank
    world_size = int(os.environ.get('WORLD_SIZE', 8))
    
    parser = argparse.ArgumentParser(description='训练SAR-EO VAE模型 (DDP)')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    # 不再需要 world_size 参数，由 torchrun 自动设置
    args = parser.parse_args()
    
    # 设置设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    
    # 初始化分布式环境
    setup(rank, world_size)
    
    # 加载配置（所有进程都需要）
    if rank == 0:
        print(f"Using device: {device}")
        print(f"World size: {world_size}")
        
        with open(f'{args.data_dir}/configs/default.yaml', 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {'model': {'image_size': 224, 'latent_dim': 512, 'num_classes': 10}}
    
    # 同步配置
    config_tensor = torch.tensor([config['model']['image_size'], config['model']['latent_dim'], config['model']['num_classes']], dtype=torch.int32)
    dist.broadcast(config_tensor, src=0)
    config['model']['image_size'] = config_tensor[0].item()
    config['model']['latent_dim'] = config_tensor[1].item()
    config['model']['num_classes'] = config_tensor[2].item()
    
    # 所有进程都加载数据
    train_loader, val_loader = create_dataloaders(
        f'{args.data_dir}/data',
        batch_size=args.batch_size,
        image_size=config['model']['image_size'],
        label_csv=f'{args.data_dir}/data/MAVIC_labels.csv',
        val_batch_size=64
    )
    
    # 包装 train_loader 的 sampler
    train_loader = DataLoader(
        train_loader.dataset,
        batch_size=args.batch_size,
        sampler=DistributedSampler(train_loader.dataset, num_replicas=world_size, rank=rank, shuffle=True),
        num_workers=4,
        pin_memory=True
    )
    
    if rank == 0:
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        
        # 创建输出目录
        os.makedirs(f'{args.output_dir}/checkpoints', exist_ok=True)
        os.makedirs(f'{args.output_dir}/logs', exist_ok=True)
        
        # Focal Loss with class weights
        cls_criterion = FocalLoss(alpha=1.0, gamma=2.0, reduction='mean')
    else:
        cls_criterion = FocalLoss(alpha=1.0, gamma=2.0, reduction='mean')
    
    # 同步所有进程
    dist.barrier()
    
    # 在每个进程上创建模型
    model = SAR_EO_VAE(config['model']).to(device)
    classifier = ImageClassifier(
        input_dim=512,
        num_classes=config['model']['num_classes'],
        dropout=0.3
    ).to(device)
    
    # DDP 包装
    model = DDP(model, device_ids=[rank], output_device=rank)
    classifier = DDP(classifier, device_ids=[rank], output_device=rank)
    
    optimizer = optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=args.lr)
    
    # 主进程保存检查点
    if rank == 0:
        writer = SummaryWriter(f'{args.output_dir}/logs')
        best_accuracy = 0
        
        # 训练循环
        for epoch in range(1, args.epochs + 1):
            # 训练
            train_metrics = train_epoch(
                rank, model, classifier, train_loader,
                cls_criterion, optimizer, device, epoch, world_size
            )
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, Recon: {train_metrics['recon_loss']:.4f}, Cls: {train_metrics['cls_loss']:.4f}, Contrastive: {train_metrics['contrastive_loss']:.4f}")
            
            # 验证
            val_metrics = validate(rank, model, classifier, val_loader, cls_criterion, device)
            print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
            
            # 记录到 tensorboard
            writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
            writer.add_scalar('Train/Recon', train_metrics['recon_loss'], epoch)
            writer.add_scalar('Train/Cls', train_metrics['cls_loss'], epoch)
            writer.add_scalar('Train/Contrastive', train_metrics['contrastive_loss'], epoch)
            writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
            
            # 保存最佳模型
            if val_metrics['accuracy'] > best_accuracy:
                best_accuracy = val_metrics['accuracy']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'classifier_state_dict': classifier.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'accuracy': best_accuracy,
                }, f'{args.output_dir}/checkpoints/best_model.pth')
                print(f"Saved best model with accuracy: {best_accuracy:.4f}")
            
            # 定期保存
            if epoch % 5 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),
                    'classifier_state_dict': classifier.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, f'{args.output_dir}/checkpoints/epoch_{epoch}.pth')
        
        writer.close()
        print("Training completed!")
    else:
        # 其他进程只执行训练
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(
                rank, model, classifier, train_loader,
                cls_criterion, optimizer, device, epoch, world_size
            )
            val_metrics = validate(rank, model, classifier, val_loader, cls_criterion, device)
    
    cleanup()


if __name__ == '__main__':
    main()
