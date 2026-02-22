import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from datetime import timedelta

from models import SAR_EO_VAE, create_classifier
from models.classifier import ImOODClassifier
from losses import FocalLoss
from data.dataset import PBVSDataset, get_transforms


def setup(rank, world_size):
    """设置分布式训练环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=timedelta(minutes=30))


def cleanup():
    """清理分布式环境"""
    dist.destroy_process_group()


def train_epoch_ddp(vae_model, classifier, train_loader, criterion, optimizer, device, epoch, rank):
    """训练一个epoch (DDP)"""
    vae_model.train()
    classifier.train()
    
    total_loss = 0
    total_recon_loss = 0
    total_cls_loss = 0
    
    if rank == 0:
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    else:
        pbar = train_loader
    
    for batch_idx, batch in enumerate(pbar):
        sar = batch['sar'].to(device)
        eo = batch['eo'].to(device) if batch['eo'] is not None else None
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        eo_recon, latent = vae_model(sar, return_latent=True)
        
        # 分类
        logits, energy, ood_prob = classifier(latent)
        
        # 计算损失
        if eo is not None:
            recon_loss = nn.functional.l1_loss(eo_recon, eo)
        else:
            recon_loss = 0
        
        cls_loss = criterion(logits, labels)
        
        # 总损失
        loss = cls_loss + 0.1 * recon_loss
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_recon_loss += recon_loss.item() if recon_loss > 0 else 0
        total_cls_loss += cls_loss.item()
        
        if rank == 0:
            pbar.set_postfix({'loss': loss.item(), 'cls': cls_loss.item()})
    
    # 同步所有进程的平均损失
    world_size = dist.get_world_size()
    total_loss_tensor = torch.tensor([total_loss / len(train_loader)]).to(device)
    total_cls_tensor = torch.tensor([total_cls_loss / len(train_loader)]).to(device)
    total_recon_tensor = torch.tensor([total_recon_loss / len(train_loader)]).to(device)
    
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_cls_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_recon_tensor, op=dist.ReduceOp.SUM)
    
    return {
        'loss': total_loss_tensor.item() / world_size,
        'cls_loss': total_cls_tensor.item() / world_size,
        'recon_loss': total_recon_tensor.item() / world_size
    }


def validate_ddp(vae_model, classifier, val_loader, criterion, device, rank):
    """验证 (DDP)"""
    vae_model.eval()
    classifier.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in val_loader:
            sar = batch['sar'].to(device)
            eo = batch['eo'].to(device) if batch['eo'] is not None else None
            labels = batch['label'].to(device)
            
            eo_recon, latent = vae_model(sar, return_latent=True)
            logits, energy, ood_prob = classifier(latent)
            
            if eo is not None:
                recon_loss = nn.functional.l1_loss(eo_recon, eo)
            else:
                recon_loss = 0
            
            cls_loss = criterion(logits, labels)
            loss = cls_loss + 0.1 * recon_loss
            
            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    # 同步
    world_size = dist.get_world_size()
    total_loss_tensor = torch.tensor([total_loss / len(val_loader)]).to(device)
    correct_tensor = torch.tensor([correct]).to(device)
    total_tensor = torch.tensor([total]).to(device)
    
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(correct_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
    
    accuracy = 100. * correct_tensor.item() / total_tensor.item()
    
    return {
        'loss': total_loss_tensor.item() / world_size,
        'accuracy': accuracy
    }


def main():
    parser = argparse.ArgumentParser(description='Train SAR-EO VAE with DDP')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output')
    parser.add_argument('--config', type=str, default='/home/csgrad/cxu26/pbvs1/configs/default.yaml')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--world_size', type=int, default=8)
    args = parser.parse_args()
    
    # 使用本地rank
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = args.world_size
    
    print(f"[Rank {local_rank}] Starting setup...")
    setup(local_rank, world_size)
    print(f"[Rank {local_rank}] Setup complete!")
    
    # 同步所有进程
    dist.barrier()
    print(f"[Rank {local_rank}] Barrier passed!")
    
    # 设置设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    print(f"[Rank {local_rank}] Using device: {device}")
    
    # 加载配置
    if os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {'latent_dim': 512, 'num_classes': 10}
    
    # 创建数据集
    print(f"[Rank {local_rank}] Loading train dataset...")
    train_dataset = PBVSDataset(
        root_dir=args.data_dir,
        split='train',
        transform=get_transforms('train', 64),
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv')
    )
    print(f"[Rank {local_rank}] Train dataset loaded: {len(train_dataset)} samples")
    
    val_dataset = PBVSDataset(
        root_dir=args.data_dir,
        split='val',
        transform=get_transforms('val', 64),
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv')
    )
    print(f"[Rank {local_rank}] Val dataset loaded: {len(val_dataset)} samples")
    
    # 创建分布式采样器
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True
    )
    
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_dataset, num_replicas=world_size, rank=local_rank, shuffle=False
    )
    
    # 创建DataLoader
    print(f"[Rank {local_rank}] Creating DataLoader...")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, 
        sampler=train_sampler, num_workers=4, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        sampler=val_sampler, num_workers=4, pin_memory=True
    )
    print(f"[Rank {local_rank}] DataLoaders created!")
    
    # 计算类别权重
    labels = [s['label'] for s in train_dataset.samples]
    classes = torch.unique(torch.tensor(labels))
    from sklearn.utils.class_weight import compute_class_weight
    weights = compute_class_weight('balanced', classes=classes.numpy(), y=labels)
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    
    # 创建模型
    vae_model = SAR_EO_VAE(config).to(device)
    classifier = ImOODClassifier(
        input_dim=config.get('latent_dim', 512),
        num_classes=config.get('num_classes', 10)
    ).to(device)
    
    # DDP包装
    vae_model = DDP(vae_model, device_ids=[local_rank])
    classifier = DDP(classifier, device_ids=[local_rank])
    
    # 损失函数和优化器
    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = optim.AdamW(
        list(vae_model.parameters()) + list(classifier.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    if local_rank == 0:
        print(f'Using device: {device}')
        print(f'Train samples: {len(train_dataset)}')
        print(f'Val samples: {len(val_dataset)}')
        writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    best_val_acc = 0
    
    for epoch in range(1, args.epochs + 1):
        # 每个epoch重新设置sampler
        train_sampler.set_epoch(epoch)
        
        train_metrics = train_epoch_ddp(
            vae_model, classifier, train_loader, 
            criterion, optimizer, device, epoch, local_rank
        )
        
        val_metrics = validate_ddp(
            vae_model, classifier, val_loader, 
            criterion, device, local_rank
        )
        
        scheduler.step()
        
        if local_rank == 0:
            print(f'Epoch {epoch}/{args.epochs} - '
                  f'Train Loss: {train_metrics["loss"]:.4f}, '
                  f'Val Acc: {val_metrics["accuracy"]:.2f}%')
            
            writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
            writer.add_scalar('Train/Cls_Loss', train_metrics['cls_loss'], epoch)
            writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
            
            # 保存最佳模型
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                torch.save({
                    'epoch': epoch,
                    'vae_state_dict': vae_model.module.state_dict(),
                    'classifier_state_dict': classifier.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_metrics['accuracy']
                }, os.path.join(args.output_dir, 'best_model.pth'))
                print(f'Saved best model with acc: {best_val_acc:.2f}%')
            
            if epoch % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'vae_state_dict': vae_model.module.state_dict(),
                    'classifier_state_dict': classifier.module.state_dict(),
                }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    if local_rank == 0:
        writer.close()
        print(f'\nTraining completed! Best val acc: {best_val_acc:.2f}%')
    
    cleanup()


if __name__ == '__main__':
    main()
