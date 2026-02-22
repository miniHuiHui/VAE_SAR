import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
from models.vae_model_new import SAR_EO_VAE
from models.classifier_new import ImageClassifier
from losses import FocalLoss
from data.dataset import create_dataloaders


def train_epoch(model, classifier, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch：EO Encoder + SAR Encoder + Contrastive Loss"""
    model.train()
    classifier.train()
    
    total_loss = 0
    total_recon_loss = 0
    total_cls_loss = 0
    total_contrastive_loss = 0
    
    # 移除进度条，每100个batch打印一次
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
        # 使用 model.module 访问 DataParallel 包装前的原始模型
        sar_latent = model.module.encode_sar(sar)
        
        # 3. Balanced Contrastive Loss: 让EO和SAR的latent接近
        # 使用normalized cosine similarity
        eo_latent_norm = F.normalize(eo_latent, dim=1)
        sar_latent_norm = F.normalize(sar_latent, dim=1)
        
        # 计算相似度矩阵
        similarity = torch.matmul(eo_latent_norm, sar_latent_norm.T)  # (batch, batch)
        
        # 对角线是正样本（EO和SAR是配对的）
        labels_for_contrastive = torch.arange(eo.size(0), device=device)
        
        # InfoNCE loss
        contrastive_loss = F.cross_entropy(similarity * 10, labels_for_contrastive)
        
        # 4. 用SAR的latent解码并进行分类
        eo_recon_from_sar = model.module.decode(sar_latent)
        logits, energy = classifier(eo_images=eo_recon_from_sar, return_ood_score=False)
        cls_loss = criterion(logits, labels)
        
        # 联合损失 - 调整权重减少过拟合
        # 增加contrastive loss权重让模态对齐更好
        # 减少classification loss权重减少过拟合
        loss = 0.2 * recon_loss + 0.3 * cls_loss + 1.0 * contrastive_loss
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录损失
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_cls_loss += cls_loss.item()
        total_contrastive_loss += contrastive_loss.item()
        
        # 每100个batch打印一次
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}, Cls: {cls_loss.item():.4f}, Recon: {recon_loss.item():.4f}, Contrastive: {contrastive_loss.item():.4f}")
    
    n_batches = len(train_loader)
    return {
        'loss': total_loss / n_batches,
        'recon_loss': total_recon_loss / n_batches,
        'cls_loss': total_cls_loss / n_batches,
        'contrastive_loss': total_contrastive_loss / n_batches
    }


def validate(model, classifier, val_loader, criterion, device):
    """验证模型"""
    # 清理GPU缓存
    torch.cuda.empty_cache()
    
    model.eval()
    classifier.eval()
    
    total_loss = 0
    total_correct = 0
    total_samples = 0
    
    all_preds = []
    all_labels = []
    all_energies = []
    all_ood_labels = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            # 验证时：SAR图像 -> SAR投影器 -> Latent -> Decoder -> EO_recon -> Classifier
            sar = batch['sar'].to(device)
            labels = batch['label'].to(device)
            is_ood = batch['is_ood'].to(device)
            
            # SAR图像经过投影器得到latent，再送入decoder
            eo_recon = model(sar_images=sar)
            
            # 分类（不使用OOD）
            logits, energy = classifier(eo_images=eo_recon, return_ood_score=False)
            
            # 计算准确率（只对ID样本，label != -1）
            preds = logits.argmax(dim=1)
            # 只对非OOD样本（label != -1）计算准确率
            id_mask = labels != -1
            if id_mask.sum() > 0:
                id_preds = preds[id_mask]
                id_labels = labels[id_mask]
                correct = (id_preds == id_labels).sum().item()
                total_correct += correct
                total_samples += id_mask.sum().item()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_energies.extend(energy.cpu().numpy())
            all_ood_labels.extend(is_ood.cpu().numpy())
            
            # 每10个batch清理一次GPU缓存
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
    
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    return {
        'accuracy': accuracy,
        'preds': np.array(all_preds),
        'labels': np.array(all_labels),
        'energies': np.array(all_energies),
        'ood_labels': np.array(all_ood_labels)
    }


def main():
    parser = argparse.ArgumentParser(description='训练SAR-EO VAE模型')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 加载配置
    config_path = os.path.join(args.data_dir, 'configs', 'default.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'latent_dim': 512,
            'image_size': 224,
            'num_classes': 10,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
            'num_epochs': args.epochs
        }
    
    # 覆盖配置
    config['batch_size'] = args.batch_size
    config['num_epochs'] = args.epochs
    
    print('Loading data...')
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=config.get('image_size', 224),
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv'),
        val_batch_size=64  # 使用更小的batch size用于验证
    )
    
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print(f'Class weights: {class_weights}')
    
    # 创建模型
    print('Creating model...')
    vae_model = SAR_EO_VAE(config).to(device)
    
    # 使用对EO重建图像的分类器
    classifier = ImageClassifier(
        input_dim=512,  # 输入是EO图像经过CNN特征提取后的维度
        num_classes=config.get('num_classes', 10),
        energy_temperature=1.0
    ).to(device)
    
    # 多GPU支持
    if torch.cuda.device_count() > 1:
        print(f'Using {torch.cuda.device_count()} GPUs!')
        vae_model = nn.DataParallel(vae_model)
        classifier = nn.DataParallel(classifier)
    
    # 损失函数
    cls_criterion = FocalLoss(alpha=class_weights.to(device), gamma=2.0)
    
    # 优化器
    params = list(vae_model.parameters()) + list(classifier.parameters())
    optimizer = optim.AdamW(params, lr=config.get('learning_rate', 1e-4), weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.get('num_epochs', 100)
    )
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    # 训练循环
    best_val_acc = 0
    
    for epoch in range(1, config.get('num_epochs', 100) + 1):
        print(f'\nEpoch {epoch}/{config.get("num_epochs", 100)}')
        
        # 训练
        train_metrics = train_epoch(
            vae_model, classifier, train_loader, 
            cls_criterion, optimizer, device, epoch
        )
        
        print(f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Recon: {train_metrics['recon_loss']:.4f}, "
              f"Cls: {train_metrics['cls_loss']:.4f}")
        
        # 验证
        val_metrics = validate(
            vae_model, classifier, val_loader,
            cls_criterion, device
        )
        
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}", flush=True)
        
        # 记录到tensorboard
        writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
        writer.add_scalar('Train/Recon_Loss', train_metrics['recon_loss'], epoch)
        writer.add_scalar('Train/Cls_Loss', train_metrics['cls_loss'], epoch)
        writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
        
        # 保存最佳模型
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'vae_model': vae_model.state_dict(),
                'classifier': classifier.state_dict(),
                'optimizer': optimizer.state_dict(),
                'accuracy': best_val_acc
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f'Saved best model with accuracy: {best_val_acc:.4f}')
        
        scheduler.step()
    
    writer.close()
    print('Training completed!')


if __name__ == '__main__':
    main()
