import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ClassificationHead(nn.Module):
    """分类头：10类分类"""
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3):
        super(ClassificationHead, self).__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes)
        )
    
    def forward(self, latent):
        """前向传播"""
        return self.classifier(latent)


class ImOODClassifier(nn.Module):
    """ImOOD风格的分类头：同时进行分类和OOD检测
    
    ImOOD核心思想：
    1. 能量分数(Energy Score)：基于softmax输出的负对数和
    2. 重建误差：ID样本应有较低的重建误差
    3. 特征距离：在latent空间中与ID样本的距离
    """
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3, energy_temperature=1.0):
        """
        Args:
            input_dim: 输入特征维度
            num_classes: 类别数
            dropout: dropout比率
            energy_temperature: 能量分数的温度参数
        """
        super(ImOODClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.energy_temperature = energy_temperature
        
        # 共享特征层
        self.shared = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 分类头
        self.classifier = nn.Linear(input_dim // 2, num_classes)
        
        # OOD检测头
        self.ood_head = nn.Sequential(
            nn.Linear(input_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, latent, return_ood_score=True):
        """
        Args:
            latent: 输入latent向量 (batch_size, input_dim)
            return_ood_score: 是否返回OOD分数
        Returns:
            logits: 分类logits
            energy: 能量分数（用于OOD检测）
            ood_prob: OOD概率（可选）
        """
        # 共享特征
        features = self.shared(latent)
        
        # 分类logits
        logits = self.classifier(features)
        
        # 计算能量分数
        energy = self.compute_energy(logits)
        
        if return_ood_score:
            # OOD概率
            ood_prob = self.ood_head(features)
            return logits, energy, ood_prob.squeeze(-1)
        
        return logits, energy
    
    def compute_energy(self, logits):
        """计算能量分数
        
        Energy Score = -log(sum(exp(logits / T)))
        
        较低的分数表示更确定是ID样本
        """
        return -self.energy_temperature * torch.logsumexp(
            logits / self.energy_temperature, dim=-1
        )
    
    def get_ood_score(self, latent):
        """获取OOD分数（用于推理时判断）"""
        with torch.no_grad():
            logits, energy, _ = self.forward(latent)
            
            # 结合能量和最大softmax概率
            probs = F.softmax(logits, dim=-1)
            max_prob, _ = probs.max(dim=-1)
            
            # OOD分数 = 能量 + (1 - 最大概率)
            # 较低的分数更可能是ID
            ood_score = energy - max_prob
            
        return ood_score, energy, max_prob


class MultiTaskClassifier(nn.Module):
    """多任务分类器：分类 + OOD检测 + 重建误差
    
    综合多个信号进行OOD判断
    """
    
    def __init__(self, input_dim=512, num_classes=10, dropout=0.3):
        super(MultiTaskClassifier, self).__init__()
        
        self.num_classes = num_classes
        
        # 特征编码
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 分类头
        self.classifier = nn.Linear(256, num_classes)
        
        # OOD检测头（基于特征）
        self.ood_scorer = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # 用于存储ID样本的统计信息
        self.register_buffer('id_mean', torch.zeros(256))
        self.register_buffer('id_var', torch.ones(256))
        self.id_samples_seen = 0
    
    def forward(self, latent, return_ood_score=True):
        """前向传播"""
        features = self.encoder(latent)
        
        # 分类
        logits = self.classifier(features)
        
        if return_ood_score:
            # OOD分数
            ood_prob = self.ood_scorer(features).squeeze(-1)
            return logits, ood_prob
        
        return logits
    
    def update_id_stats(self, features):
        """更新ID样本的统计信息（用于推理时判断）"""
        # 滑动平均更新统计信息
        alpha = 0.01
        self.id_mean = (1 - alpha) * self.id_mean + alpha * features.mean(dim=0)
        self.id_var = (1 - alpha) * self.id_var + alpha * features.var(dim=0)
        self.id_samples_seen += features.size(0)
    
    def compute_mahalanobis_score(self, features):
        """计算马氏距离分数"""
        if self.id_samples_seen < 10:
            return torch.zeros(features.size(0), device=features.device)
        
        # 马氏距离
        diff = features - self.id_mean
        inv_cov = 1.0 / (self.id_var + 1e-6)
        maha_dist = (diff * inv_cov * diff).sum(dim=-1)
        
        return maha_dist


class EnergyBasedOODDetector(nn.Module):
    """基于能量的OOD检测器（独立模块）"""
    
    def __init__(self, temperature=1.0):
        super(EnergyBasedOODDetector, self).__init__()
        self.temperature = temperature
    
    def forward(self, logits):
        """
        Args:
            logits: 分类logits
        Returns:
            energy: 能量分数
        """
        return -self.temperature * torch.logsumexp(
            logits / self.temperature, dim=-1
        )
    
    def detect_ood(self, latent, classifier, threshold=None):
        """
        检测OOD样本
        
        Args:
            latent: 输入latent向量
            classifier: 分类器
            threshold: OOD阈值（如果没有提供，需要从验证集学习）
        Returns:
            is_ood: OOD标签
            ood_score: OOD分数
        """
        with torch.no_grad():
            if hasattr(classifier, 'forward'):
                logits = classifier(latent)
            else:
                logits = classifier
            
            ood_score = -self.forward(logits)
            
            if threshold is not None:
                is_ood = ood_score > threshold
            else:
                is_ood = None
        
        return is_ood, ood_score


def create_classifier(choice='imood', **kwargs):
    """分类器工厂函数"""
    
    if choice == 'simple':
        return ClassificationHead(**kwargs)
    elif choice == 'imood':
        return ImOODClassifier(**kwargs)
    elif choice == 'multitask':
        return MultiTaskClassifier(**kwargs)
    else:
        raise ValueError(f"Unknown classifier type: {choice}")


if __name__ == '__main__':
    # 测试
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试ImOOD分类器
    classifier = ImOODClassifier(
        input_dim=512,
        num_classes=10,
        energy_temperature=1.0
    ).to(device)
    
    latent = torch.randn(4, 512).to(device)
    
    with torch.no_grad():
        logits, energy, ood_prob = classifier(latent)
    
    print(f"Latent shape: {latent.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Energy shape: {energy.shape}")
    print(f"OOD prob shape: {ood_prob.shape}")
    print(f"Energy values: {energy}")
    
    # 测试OOD分数
    ood_score, e, p = classifier.get_ood_score(latent)
    print(f"\nOOD score: {ood_score}")
