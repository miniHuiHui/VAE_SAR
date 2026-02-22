import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageClassifier(nn.Module):
    """图像分类器：对EO重建图像进行分类
    
    输入: EO重建图像 (batch_size, 3, H, W)
    输出: 类别 logits, energy, OOD概率
    """
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3, energy_temperature=1.0):
        super(ImageClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.energy_temperature = energy_temperature
        
        # 使用CNN对图像进行特征提取 - 简化版
        self.feature_extractor = nn.Sequential(
            # 224x224 -> 112x112
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 112x112 -> 56x56
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 56x56 -> 28x28
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 28x28 -> 14x14
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # 自适应池化，确保输出固定维度
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 分类头
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Linear(256, num_classes)
        
        self.ood_head = nn.Sequential(
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, eo_images, return_ood_score=True):
        """
        Args:
            eo_images: EO图像 (batch_size, 3, H, W)
            return_ood_score: 是否返回OOD分数
        Returns:
            logits: 类别logits
            energy: 能量分数
            ood_prob: OOD概率
        """
        features = self.feature_extractor(eo_images)
        features = self.shared(features)
        
        logits = self.classifier(features)
        energy = self.compute_energy(logits)
        
        if return_ood_score:
            ood_prob = self.ood_head(features)
            return logits, energy, ood_prob.squeeze(-1)
        return logits, energy
    
    def compute_energy(self, logits):
        return -self.energy_temperature * torch.logsumexp(
            logits / self.energy_temperature, dim=-1
        )


class LatentClassifier(nn.Module):
    """Latent空间分类器（备用）
    
    输入: latent向量 (batch_size, latent_dim)
    输出: 类别 logits, energy, OOD概率
    """
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3, energy_temperature=1.0):
        super(LatentClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.energy_temperature = energy_temperature
        
        self.shared = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Linear(input_dim // 2, num_classes)
        
        self.ood_head = nn.Sequential(
            nn.Linear(input_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, latent, return_ood_score=True):
        """
        Args:
            latent: latent向量
            return_ood_score: 是否返回OOD分数
        Returns:
            logits: 类别logits
            energy: 能量分数
            ood_prob: OOD概率
        """
        features = self.shared(latent)
        logits = self.classifier(features)
        energy = self.compute_energy(logits)
        
        if return_ood_score:
            ood_prob = self.ood_head(features)
            return logits, energy, ood_prob.squeeze(-1)
        return logits, energy
    
    def compute_energy(self, logits):
        return -self.energy_temperature * torch.logsumexp(
            logits / self.energy_temperature, dim=-1
        )


# 保留原来的ImOODClassifier以兼容
class ImOODClassifier(nn.Module):
    """原始的ImOODClassifier（对latent进行分类）"""
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3, energy_temperature=1.0):
        super(ImOODClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.energy_temperature = energy_temperature
        
        self.shared = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Linear(input_dim // 2, num_classes)
        
        self.ood_head = nn.Sequential(
            nn.Linear(input_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, latent, return_ood_score=True):
        features = self.shared(latent)
        logits = self.classifier(features)
        energy = self.compute_energy(logits)
        
        if return_ood_score:
            ood_prob = self.ood_head(features)
            return logits, energy, ood_prob.squeeze(-1)
        return logits, energy
    
    def compute_energy(self, logits):
        return -self.energy_temperature * torch.logsumexp(
            logits / self.energy_temperature, dim=-1
        )
