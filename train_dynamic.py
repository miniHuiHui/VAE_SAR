import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from models.vae_model_new import SAR_EO_VAE
from models.classifier_new import ImageClassifier
from losses import FocalLoss
from data.dataset import create_dataloaders


class DynamicLossBalancer:
    """基于NTK的动态loss平衡器 - 根据loss的梯度幅度自动调整权重"""
    def __init__(self, init_weights={'recon': 1.0, 'contrastive': 1.0, 'cls': 0.3}, 
                 momentum=0.99, min_weight=0.1, max_weight=10.0):
        self.weights = init_weights
        self.momentum = momentum
        self.loss_history = {k: [] for k in init_weights.keys()}
        self.min_weight = min_weight
        self.max_weight = max_weight
        
    def update(self, losses_dict):
        """根据loss变化率动态调整权重"""
        for key, loss_val in losses_dict.items():
            if key in self.weights:
                self.loss_history[key].append(loss_val)
                
                # 只保留最近100个记录
                if len(self.loss_history[key]) > 100:
                    self.loss_history[key] = self.loss_history[key][-100:]
                
                # 计算loss的变化趋势
                if len(self.loss_history[key]) >= 10:
                    recent = self.loss_history[key][-10:]
                    older = self.loss_history[key][-20:-10] if len(self.loss_history[key]) >= 20 else recent
                    
                    # 如果loss在下降，增加权重；反之减少
                    recent_mean = np.mean(recent)
                    older_mean = np.mean(older) if older else recent_mean
                    
                    if older_mean > 0:
                        ratio = older_mean / (recent_mean + 1e-8)
                        # 平滑更新权重
                        self.weights[key] = self.weights[key] * self.momentum + (ratio * (1 - self.momentum))
                        self.weights[key] = max(self.min_weight, min(self.max_weight, self.weights[key]))
        
        return self.weights


def train_epoch_dynamic(model, classifier, train_loader, criterion, optimizer, device, epoch, 
                         total_epochs, loss_balancer, use_amp=True):
    """训练一个epoch：支持动态loss平衡和两阶段训练"""
    model.train()
    classifier.train()
    
    # 两阶段训练策略
    # 阶段1 (epoch 1-15): 只训练recon + contrastive
    # 阶段2 (epoch 16-25): 逐步加入cls
    # 阶段3 (epoch 26+): 全部加入
    if epoch <= 15:
        phase = "recon_contrastive"
        cls_weight_schedule = 0.0
    elif epoch <= 25:
        phase = "transition"
        cls_weight_schedule = (epoch - 15) / 10.0 * 0.3  # 0 -> 0.3
    else:
        phase = "full"
        cls_weight_schedule = 0.3
    
    total_loss = 0
    total_recon_loss = 0
    total_cls_loss = 0
    total_contrastive_loss = 0
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    for batch_idx, batch in enumerate(train_loader):
        eo = batch['eo'].to(device, non_blocking=True)
        sar = batch['sar'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast(enabled=use_amp):
            # 1. EO Encoder -> Latent -> Decoder -> 重建EO
            eo_recon, eo_latent = model(eo_images=eo, return_latent=True)
            # 确保 eo_recon 与 eo 尺寸一致
            if eo_recon.shape != eo.shape:
                eo_recon = F.interpolate(eo_recon, size=eo.shape[-2:], mode='bilinear', align_corners=False)
            recon_loss = F.l1_loss(eo_recon, eo)
            
            # 2. SAR Encoder -> Latent
            sar_latent = model.module.encode_sar(sar)
            
            # 3. Contrastive Loss
            eo_latent_norm = F.normalize(eo_latent, dim=1)
            sar_latent_norm = F.normalize(sar_latent, dim=1)
            similarity = torch.matmul(eo_latent_norm, sar_latent_norm.T)
            labels_for_contrastive = torch.arange(eo.size(0), device=device)
            contrastive_loss = F.cross_entropy(similarity * 10, labels_for_contrastive)
            
            # 4. 分类 Loss (根据阶段调整权重)
            eo_recon_from_sar = model.module.decode(sar_latent)
            logits, energy = classifier(eo_images=eo_recon_from_sar, return_ood_score=False)
            cls_loss = criterion(logits, labels)
            
            # 获取动态权重
            current_weights = loss_balancer.update({
                'recon': recon_loss.item(),
                'contrastive': contrastive_loss.item(),
                'cls': cls_loss.item()
            })
            
            # 两阶段训练：早期只训练recon和contrastive
            loss = (current_weights['recon'] * recon_loss + 
                    current_weights['contrastive'] * contrastive_loss +
                    cls_weight_schedule * current_weights['cls'] * cls_loss)
        
        # 反向传播
        scaler.scale(loss).backward()
        
        # 梯度裁剪
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        # 记录损失
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_cls_loss += cls_loss.item()
        total_contrastive_loss += contrastive_loss.item()
        
        # 每100个batch打印一次
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}[{phase}], Batch {batch_idx}/{len(train_loader)}, "
                  f"Loss: {loss.item():.4f}, Cls: {cls_loss.item():.4f}, "
                  f"Recon: {recon_loss.item():.4f}, Contrastive: {contrastive_loss.item():.4f}, "
                  f"w_cls: {cls_weight_schedule:.2f}", flush=True)
    
    n_batches = len(train_loader)
    return {
        'loss': total_loss / n_batches,
        'recon_loss': total_recon_loss / n_batches,
        'cls_loss': total_cls_loss / n_batches,
        'contrastive_loss': total_contrastive_loss / n_batches,
        'phase': phase
    }


def validate(model, classifier, val_loader, criterion, device):
    """验证模型"""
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
                total_correct += (id_preds == id_labels).sum().item()
                total_samples += id_mask.sum().item()
            
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
    
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    return {'accuracy': accuracy}


def main():
    parser = argparse.ArgumentParser(description='训练SAR-EO VAE模型 - 动态Loss平衡')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=512)
    args = parser.parse_args()
    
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
            'image_size': 64,
            'num_classes': 10,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
            'num_epochs': args.epochs
        }
    
    config['batch_size'] = args.batch_size
    config['num_epochs'] = args.epochs
    # 从 model 子配置或顶层读取 image_size，确保与模型一致
    model_cfg = config.get('model', config)
    image_size = model_cfg.get('image_size', config.get('image_size', 64))
    config['image_size'] = image_size
    
    print('Loading data...')
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=image_size,
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv'),
        val_batch_size=128
    )
    
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print(f'Class weights: {class_weights}')
    
    # 创建模型
    print('Creating model...')
    vae_model = SAR_EO_VAE(config).to(device)
    
    classifier = ImageClassifier(
        input_dim=512,
        num_classes=config.get('num_classes', 10),
        energy_temperature=1.0,
        dropout=0.5  # 增加dropout减少过拟合
    ).to(device)
    
    # 多GPU支持
    if torch.cuda.device_count() > 1:
        print(f'Using {torch.cuda.device_count()} GPUs!')
        vae_model = nn.DataParallel(vae_model)
        classifier = nn.DataParallel(classifier)
    
    # 损失函数 - 使用Label Smoothing
    cls_criterion = FocalLoss(alpha=class_weights.to(device), gamma=2.0)
    
    # 优化器 - 分开优化encoder和classifier
    vae_params = list(vae_model.parameters())
    cls_params = list(classifier.parameters())
    
    optimizer = optim.AdamW([
        {'params': vae_params, 'lr': 1e-4},
        {'params': cls_params, 'lr': 5e-5}  # classifier用更小的学习率
    ], weight_decay=1e-4)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    # 动态Loss平衡器
    loss_balancer = DynamicLossBalancer(
        init_weights={'recon': 1.0, 'contrastive': 1.0, 'cls': 0.3}
    )
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    # 训练循环
    best_val_acc = 0
    
    for epoch in range(1, config.get('num_epochs', 100) + 1):
        print(f'\n=== Epoch {epoch}/{config.get("num_epochs", 100)} ===')
        
        # 训练
        train_metrics = train_epoch_dynamic(
            vae_model, classifier, train_loader, 
            cls_criterion, optimizer, device, epoch,
            config.get('num_epochs', 100), loss_balancer
        )
        
        print(f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Recon: {train_metrics['recon_loss']:.4f}, "
              f"Cls: {train_metrics['cls_loss']:.4f}, "
              f"Contrastive: {train_metrics['contrastive_loss']:.4f}, "
              f"Phase: {train_metrics['phase']}")
        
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
        writer.add_scalar('Train/Contrastive_Loss', train_metrics['contrastive_loss'], epoch)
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
    print(f'Best validation accuracy: {best_val_acc:.4f}')


if __name__ == '__main__':
    main()
