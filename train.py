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

from models import SAR_EO_VAE, create_classifier
from models.classifier import ImOODClassifier
from losses import TotalLoss, FocalLoss
from data.dataset import create_dataloaders


def train_epoch(model, classifier, train_loader, criterion, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    classifier.train()
    
    total_loss = 0
    total_recon_loss = 0
    total_cls_loss = 0
    total_ood_loss = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        sar = batch['sar'].to(device)
        eo = batch['eo'].to(device) if batch['eo'] is not None else None
        labels = batch['label'].to(device)
        is_ood = batch['is_ood'].to(device)
        
        optimizer.zero_grad()
        
        # 前向传播
        eo_recon, latent = model(sar, return_latent=True)
        
        # 分类
        logits, energy, ood_prob = classifier(latent)
        
        # 计算损失
        # 重建损失
        if eo is not None:
            # 将EO resize到224以匹配recon的尺寸
            if eo.size(-1) != 224 or eo.size(-2) != 224:
                eo_resized = F.interpolate(eo, size=(224, 224), mode='bilinear', align_corners=False)
            else:
                eo_resized = eo
            recon_loss = nn.functional.l1_loss(eo_recon, eo_resized)
        else:
            recon_loss = 0
        
        # 分类损失 (Focal Loss)
        cls_loss = criterion(logits, labels)
        
        # OOD损失 (可选)
        # 使用能量分数 - energy是负值，需要取反来鼓励低能量（ID样本）
        energy_loss = -energy.mean()
        
        # 总损失
        loss = 0.3 * recon_loss + 1.0 * cls_loss + 0.1 * energy_loss
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录损失
        total_loss += loss.item()
        total_recon_loss += recon_loss.item() if isinstance(recon_loss, torch.Tensor) else recon_loss
        total_cls_loss += cls_loss.item()
        total_ood_loss += energy_loss.item()
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'cls': f'{cls_loss.item():.4f}',
            'recon': f'{recon_loss.item() if isinstance(recon_loss, torch.Tensor) else recon_loss:.4f}'
        })
    
    num_batches = len(train_loader)
    return {
        'total_loss': total_loss / num_batches,
        'recon_loss': total_recon_loss / num_batches,
        'cls_loss': total_cls_loss / num_batches,
        'ood_loss': total_ood_loss / num_batches
    }


def validate(model, classifier, val_loader, criterion, device):
    """验证模型"""
    model.eval()
    classifier.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    all_ood_scores = []
    all_is_ood = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            sar = batch['sar'].to(device)
            eo = batch['eo'].to(device) if batch['eo'] is not None else None
            labels = batch['label'].to(device)
            is_ood = batch['is_ood'].to(device)
            
            # 前向传播
            eo_recon, latent = model(sar, return_latent=True)
            
            # 分类
            logits, energy, _ = classifier(latent)
            
            # 计算损失
            if eo is not None:
                recon_loss = nn.functional.l1_loss(eo_recon, eo)
            else:
                recon_loss = 0
            
            cls_loss = criterion(logits, labels)
            loss = 0.3 * recon_loss + 1.0 * cls_loss
            
            total_loss += loss.item()
            
            # 计算准确率
            _, predicted = logits.max(1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            # 记录预测和标签
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_ood_scores.extend(energy.cpu().numpy())
            all_is_ood.extend(is_ood.cpu().numpy())
    
    num_batches = len(val_loader)
    accuracy = 100.0 * correct / total if total > 0 else 0
    
    return {
        'loss': total_loss / num_batches,
        'accuracy': accuracy,
        'preds': np.array(all_preds),
        'labels': np.array(all_labels),
        'ood_scores': np.array(all_ood_scores),
        'is_ood': np.array(all_is_ood)
    }


def compute_ood_metrics(ood_scores, is_ood):
    """计算OOD检测指标"""
    from sklearn.metrics import roc_auc_score, roc_curve
    
    # is_ood: 1=OOD, 0=ID
    # ood_scores: 能量分数，高=更可能是OOD
    
    # AUROC
    try:
        auroc = roc_auc_score(is_ood, ood_scores)
    except:
        auroc = 0.0
    
    # FPR@95%TPR
    fpr, tpr, thresholds = roc_curve(is_ood, ood_scores)
    idx = np.argmin(np.abs(tpr - 0.95))
    fpr95 = fpr[idx] if len(fpr) > 0 else 1.0
    
    return {
        'auroc': auroc,
        'fpr95': fpr95
    }


def train(args):
    """训练主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载配置
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {
            'latent_dim': 512,
            'image_size': 64,
            'num_classes': 10,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'num_epochs': args.epochs,
            'reconstruction_weight': 0.3,
            'classification_weight': 1.0,
            'ood_weight': 0.1
        }
    
    # 加载数据
    print('Loading data...')
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=config.get('image_size', 64),
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv')
    )
    
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print(f'Class weights: {class_weights}')
    
    # 创建模型
    print('Creating model...')
    vae_model = SAR_EO_VAE(config).to(device)
    
    classifier = ImOODClassifier(
        input_dim=config.get('latent_dim', 512),
        num_classes=config.get('num_classes', 10),
        energy_temperature=1.0
    ).to(device)
    
    # 多GPU支持
    if torch.cuda.device_count() > 1:
        print(f'Using {torch.cuda.device_count()} GPUs!')
        vae_model = nn.DataParallel(vae_model)
        classifier = nn.DataParallel(classifier)
    
    # 使用torch.compile加速 (如果可用)
    try:
        vae_model = torch.compile(vae_model, mode='reduce-overhead')
        classifier = torch.compile(classifier, mode='reduce-overhead')
        print('Using torch.compile for optimization')
    except Exception as e:
        print(f'torch.compile not available: {e}')
    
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
    best_ood_auc = 0
    
    for epoch in range(1, config.get('num_epochs', 100) + 1):
        print(f'\nEpoch {epoch}/{config.get("num_epochs", 100)}')
        
        # 训练
        train_metrics = train_epoch(
            vae_model, classifier, train_loader, 
            cls_criterion, optimizer, device, epoch
        )
        
        print(f"Train Loss: {train_metrics['total_loss']:.4f}, "
              f"Cls: {train_metrics['cls_loss']:.4f}, "
              f"Recon: {train_metrics['recon_loss']:.4f}")
        
        # 验证
        val_metrics = validate(
            vae_model, classifier, val_loader, 
            cls_criterion, device
        )
        
        # 计算OOD指标
        ood_metrics = compute_ood_metrics(
            val_metrics['ood_scores'], val_metrics['is_ood']
        )
        
        print(f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.2f}%, "
              f"AUROC: {ood_metrics['auroc']:.4f}, "
              f"FPR95: {ood_metrics['fpr95']:.4f}")
        
        # 记录到TensorBoard
        writer.add_scalar('Train/Loss', train_metrics['total_loss'], epoch)
        writer.add_scalar('Train/Cls_Loss', train_metrics['cls_loss'], epoch)
        writer.add_scalar('Train/Recon_Loss', train_metrics['recon_loss'], epoch)
        writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
        writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
        writer.add_scalar('Val/AUROC', ood_metrics['auroc'], epoch)
        writer.add_scalar('Val/FPR95', ood_metrics['fpr95'], epoch)
        
        # 保存最佳模型
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'vae_state_dict': vae_model.state_dict(),
                'classifier_state_dict': classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_metrics['accuracy'],
                'ood_auc': ood_metrics['auroc']
            }, os.path.join(args.output_dir, 'best_model.pth'))
            print(f'Saved best model with acc: {best_val_acc:.2f}%')
        
        # 定期保存
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'vae_state_dict': vae_model.state_dict(),
                'classifier_state_dict': classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth'))
        
        scheduler.step()
    
    writer.close()
    print(f'\nTraining completed! Best val acc: {best_val_acc:.2f}%')


def main():
    parser = argparse.ArgumentParser(description='Train SAR-EO VAE with OOD detection')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1',
                        help='Data directory')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output',
                        help='Output directory')
    parser.add_argument('--config', type=str, default='/home/csgrad/cxu26/pbvs1/configs/default.yaml',
                        help='Config file path')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    
    args = parser.parse_args()
    
    train(args)


if __name__ == '__main__':
    main()
