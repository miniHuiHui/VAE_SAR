import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionLoss(nn.Module):
    """重建损失：用于EO图像重建"""
    
    def __init__(self, loss_type='l1', use_perceptual=False):
        """
        Args:
            loss_type: 损失类型 ('l1', 'l2', 'smooth_l1')
            use_perceptual: 是否使用感知损失（需要预训练网络）
        """
        super(ReconstructionLoss, self).__init__()
        
        self.loss_type = loss_type
        self.use_perceptual = use_perceptual
        
        if loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        elif loss_type == 'l2':
            self.loss_fn = nn.MSELoss()
        elif loss_type == 'smooth_l1':
            self.loss_fn = nn.SmoothL1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self, pred, target):
        """
        Args:
            pred: 预测图像
            target: 目标图像
        Returns:
            loss: 重建损失
        """
        return self.loss_fn(pred, target)


class FocalLoss(nn.Module):
    """Focal Loss：用于处理长尾分布
    
    论文: Focal Loss for Dense Object Detection
    核心思想：减少易分类样本的损失，聚焦困难样本
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: 类别权重 (num_classes,) 或 (num_classes, 1)
            gamma: 聚焦参数
            reduction: 损失归约方式
        """
        super(FocalLoss, self).__init__()
        
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, targets):
        """
        Args:
            logits: 分类logits (batch_size, num_classes)
            targets: 目标标签 (batch_size,)
        Returns:
            loss: Focal Loss
        """
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        # 应用类别权重
        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple)):
                alpha_t = torch.tensor(self.alpha, device=logits.device)[targets]
            else:
                alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LogitAdjustedLoss(nn.Module):
    """Logit调整损失：用于处理长尾分布
    
    论文: Long-Tail Learning with Logit Adjusted Softmax
    核心思想：在logits中添加类别先验概率的调整
    """
    
    def __init__(self, num_classes, tau=1.0, reduction='mean'):
        """
        Args:
            num_classes: 类别数
            tau: 温度参数
            reduction: 损失归约方式
        """
        super(LogitAdjustedLoss, self).__init__()
        
        self.num_classes = num_classes
        self.tau = tau
        self.reduction = reduction
        
        # 类别频率的log (可学习)
        self.register_buffer('class_log_prior', torch.zeros(num_classes))
    
    def set_class_prior(self, class_counts):
        """根据类别频率设置先验"""
        class_probs = class_counts / class_counts.sum()
        self.class_log_prior = torch.log(class_probs + 1e-8)
    
    def forward(self, logits, targets):
        """
        Args:
            logits: 分类logits
            targets: 目标标签
        Returns:
            loss: Logit调整后的损失
        """
        # 添加类别先验调整
        adjusted_logits = logits - self.class_log_prior.unsqueeze(0) * self.tau
        
        loss = F.cross_entropy(adjusted_logits, targets, reduction=self.reduction)
        
        return loss


class OODLoss(nn.Module):
    """OOD检测损失：基于能量和对比学习
    
    ImOOD方法的核心损失函数
    """
    
    def __init__(self, energy_temperature=1.0, margin=1.0):
        """
        Args:
            energy_temperature: 能量温度参数
            margin: ID和OOD样本之间的能量边界
        """
        super(OODLoss, self).__init__()
        
        self.energy_temperature = energy_temperature
        self.margin = margin
    
    def energy_score(self, logits):
        """计算能量分数"""
        return -self.energy_temperature * torch.logsumexp(
            logits / self.energy_temperature, dim=-1
        )
    
    def forward(self, logits, is_ood):
        """
        Args:
            logits: 分类logits (batch_size, num_classes)
            is_ood: OOD标签 (batch_size,)，1=OOD，0=ID
        Returns:
            loss: OOD损失
        """
        energy = self.energy_score(logits)
        
        # ID样本：低能量
        # OOD样本：高能量
        id_mask = (is_ood == 0).float()
        ood_mask = (is_ood == 1).float()
        
        if id_mask.sum() > 0:
            id_energy = (energy * id_mask).sum() / (id_mask.sum() + 1e-8)
        else:
            id_energy = 0
        
        if ood_mask.sum() > 0:
            ood_energy = (energy * ood_mask).sum() / (ood_mask.sum() + 1e-8)
        else:
            ood_energy = 0
        
        # 损失：让ID样本能量低，OOD样本能量高
        # 使用hinge loss
        loss = F.relu(self.margin - ood_energy + id_energy)
        
        return loss


class ContrastiveOODLoss(nn.Module):
    """对比学习OOD损失：让ID样本在特征空间中紧凑，OOD样本远离"""
    
    def __init__(self, temperature=0.1):
        """
        Args:
            temperature: 温度参数
        """
        super(ContrastiveOODLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, features, labels, is_ood):
        """
        Args:
            features: 特征向量 (batch_size, dim)
            labels: 类别标签 (batch_size,)
            is_ood: OOD标签 (batch_size,)
        Returns:
            loss: 对比损失
        """
        # 归一化特征
        features = F.normalize(features, dim=-1)
        
        # 计算相似度矩阵
        sim_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 创建mask
        batch_size = features.size(0)
        
        # ID样本之间的正样本对
        labels_expand = labels.unsqueeze(0)
        mask_id = (labels_expand == labels_expand.T).float()
        
        # OOD样本的mask
        is_ood_expand = is_ood.unsqueeze(0)
        mask_ood = (is_ood_expand | is_ood_expand.T).float()
        
        # 只保留ID样本的正样本对
        mask_pos = mask_id * (1 - mask_ood)
        
        # 对角线mask掉
        mask_diag = torch.eye(batch_size, device=features.device)
        mask_pos = mask_pos - mask_diag
        
        # 计算exp(sim)
        exp_sim = torch.exp(sim_matrix)
        
        # 分母：所有样本的相似度之和
        denom = exp_sim.sum(dim=-1, keepdim=True)
        
        # 分子：正样本对的相似度
        numer = (exp_sim * mask_pos).sum(dim=-1)
        
        # 计算损失
        loss = -torch.log(numer / (denom.squeeze(-1) + 1e-8) + 1e-8)
        
        # 只在ID样本上计算损失
        id_mask = (is_ood == 0).float()
        if id_mask.sum() > 0:
            loss = (loss * id_mask).sum() / (id_mask.sum() + 1e-8)
        else:
            loss = loss.mean()
        
        return loss


class TotalLoss(nn.Module):
    """总损失：整合所有损失函数"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        super(TotalLoss, self).__init__()
        
        # 损失权重
        self.recon_weight = config.get('reconstruction_weight', 0.5)
        self.cls_weight = config.get('classification_weight', 1.0)
        self.ood_weight = config.get('ood_weight', 0.3)
        
        # 初始化各个损失
        self.recon_loss = ReconstructionLoss(loss_type='l1')
        self.cls_loss = FocalLoss(gamma=2.0)
        self.ood_loss = OODLoss(energy_temperature=1.0)
    
    def forward(self, outputs, targets):
        """
        Args:
            outputs: 模型输出字典
            targets: 目标字典
        Returns:
            total_loss: 总损失
            loss_dict: 各个损失的字典
        """
        loss_dict = {}
        
        # 重建损失
        if 'eo_recon' in outputs and 'eo_target' in targets:
            recon = self.recon_loss(outputs['eo_recon'], targets['eo_target'])
            loss_dict['reconstruction'] = recon
        else:
            recon = 0
        
        # 分类损失
        if 'logits' in outputs and 'labels' in targets:
            cls = self.cls_loss(outputs['logits'], targets['labels'])
            loss_dict['classification'] = cls
        else:
            cls = 0
        
        # OOD损失
        if 'logits' in outputs and 'is_ood' in targets:
            ood = self.ood_loss(outputs['logits'], targets['is_ood'])
            loss_dict['ood'] = ood
        else:
            ood = 0
        
        # 总损失
        total_loss = (
            self.recon_weight * recon +
            self.cls_weight * cls +
            self.ood_weight * ood
        )
        
        loss_dict['total'] = total_loss
        
        return total_loss, loss_dict


def create_loss(loss_type='focal', **kwargs):
    """损失函数工厂"""
    
    if loss_type == 'focal':
        return FocalLoss(**kwargs)
    elif loss_type == 'logit_adjusted':
        return LogitAdjustedLoss(**kwargs)
    elif loss_type == 'ood':
        return OODLoss(**kwargs)
    elif loss_type == 'contrastive':
        return ContrastiveOODLoss(**kwargs)
    elif loss_type == 'total':
        return TotalLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == '__main__':
    # 测试损失函数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试Focal Loss
    focal = FocalLoss(gamma=2.0).to(device)
    logits = torch.randn(4, 10).to(device)
    labels = torch.tensor([0, 1, 2, 3]).to(device)
    
    loss = focal(logits, labels)
    print(f"Focal Loss: {loss.item():.4f}")
    
    # 测试OOD Loss
    ood_loss = OODLoss().to(device)
    is_ood = torch.tensor([0, 1, 0, 1]).to(device)
    
    ood = ood_loss(logits, is_ood)
    print(f"OOD Loss: {ood.item():.4f}")
    
    # 测试总损失
    config = {
        'reconstruction_weight': 0.5,
        'classification_weight': 1.0,
        'ood_weight': 0.3
    }
    
    total_loss_fn = TotalLoss(config).to(device)
    
    outputs = {
        'eo_recon': torch.randn(4, 3, 224, 224).to(device),
        'logits': logits
    }
    
    targets = {
        'eo_target': torch.randn(4, 3, 224, 224).to(device),
        'labels': labels,
        'is_ood': is_ood
    }
    
    total_loss, loss_dict = total_loss_fn(outputs, targets)
    
    print(f"\nTotal Loss: {total_loss.item():.4f}")
    for k, v in loss_dict.items():
        print(f"  {k}: {v.item():.4f}")
