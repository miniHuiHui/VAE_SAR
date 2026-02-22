import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ProjectionNetwork(nn.Module):
    """投影网络：将SAR特征投影到EO latent space"""
    
    def __init__(self, input_dim=2048, hidden_dim=1024, output_dim=512, dropout=0.3):
        """
        Args:
            input_dim: 输入特征维度（ResNet50输出为2048）
            hidden_dim: 隐藏层维度
            output_dim: 输出latent维度
            dropout: dropout比率
        """
        super(ProjectionNetwork, self).__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.BatchNorm1d(output_dim)
        )
        
        # 可选：添加残差连接
        self.use_residual = True
        if self.use_residual:
            self.residual = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        """
        Args:
            x: 输入特征 (batch_size, input_dim)
        Returns:
            projected: 投影后的latent向量 (batch_size, output_dim)
        """
        projected = self.projection(x)
        
        if self.use_residual:
            residual = self.residual(x)
            projected = projected + residual
        
        return projected


class SARFeatureExtractor(nn.Module):
    """SAR特征提取器：使用预训练的ResNet50作为backbone
    
    注意：根据用户需求，这个不是"编码器"，而是直接提取SAR特征
    """
    
    def __init__(self, pretrained=True, freeze_layers=0):
        """
        Args:
            pretrained: 是否使用预训练权重
            freeze_layers: 冻结前N个layer (0表示不冻结)
        """
        super(SARFeatureExtractor, self).__init__()
        
        # 使用ResNet50作为backbone
        resnet = models.resnet50(pretrained=pretrained)
        
        # 移除最后的分类层
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # 添加自适应池化，确保输出固定维度
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.feature_dim = 2048
        
        # 冻结部分层
        if freeze_layers > 0:
            for i, layer in enumerate(self.backbone):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False
    
    def forward(self, x):
        """
        Args:
            x: SAR图像 (batch_size, 3, H, W)
        Returns:
            features: 特征向量 (batch_size, 2048)
        """
        features = self.backbone(x)
        # 自适应池化到1x1
        features = self.adaptive_pool(features)
        features = features.view(features.size(0), -1)  # flatten
        return features


class LatentSpaceMapper(nn.Module):
    """Latent Space映射器：将SAR直接映射到EO latent space
    
    这是一个更简单的实现，直接使用MLP进行映射
    """
    
    def __init__(self, input_dim=2048, latent_dim=512, use_bn=True):
        """
        Args:
            input_dim: 输入维度
            latent_dim: 输出latent维度
            use_bn: 是否使用BatchNorm
        """
        super(LatentSpaceMapper, self).__init__()
        
        layers = []
        hidden_dim = 1024
        
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Dropout(0.3))
        
        layers.append(nn.Linear(hidden_dim, latent_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(latent_dim))
        
        self.mapper = nn.Sequential(*layers)
    
    def forward(self, x):
        """将SAR特征映射到EO latent space"""
        return self.mapper(x)


class CrossModalProjection(nn.Module):
    """跨模态投影模块：SAR → EO latent space
    
    整合特征提取和投影的完整模块
    """
    
    def __init__(self, backbone_pretrained=True, latent_dim=512, freeze_backbone=0):
        """
        Args:
            backbone_pretrained: 是否使用预训练的backbone
            latent_dim: 输出的latent维度
            freeze_backbone: 冻结backbone的层数
        """
        super(CrossModalProjection, self).__init__()
        
        # SAR特征提取器
        self.feature_extractor = SARFeatureExtractor(
            pretrained=backbone_pretrained,
            freeze_layers=freeze_backbone
        )
        
        # 投影网络
        self.projection = ProjectionNetwork(
            input_dim=self.feature_extractor.feature_dim,
            hidden_dim=1024,
            output_dim=latent_dim,
            dropout=0.3
        )
        
        self.latent_dim = latent_dim
    
    def forward(self, sar_images):
        """
        Args:
            sar_images: SAR图像 (batch_size, 3, H, W)
        Returns:
            latent: EO latent space中的向量 (batch_size, latent_dim)
        """
        # 将SAR图像resize到224x224以适配ResNet50
        if sar_images.size(-1) != 224 or sar_images.size(-2) != 224:
            sar_images = F.interpolate(sar_images, size=(224, 224), 
                                       mode='bilinear', align_corners=False)
        
        # 提取特征
        features = self.feature_extractor(sar_images)
        
        # 投影到EO latent space
        latent = self.projection(features)
        
        return latent
    
    def get_feature_dim(self):
        """获取特征维度"""
        return self.feature_extractor.feature_dim


if __name__ == '__main__':
    # 测试
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = CrossModalProjection(
        backbone_pretrained=False,
        latent_dim=512
    ).to(device)
    
    # 测试输入
    x = torch.randn(4, 3, 224, 224).to(device)
    
    with torch.no_grad():
        latent = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Latent shape: {latent.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
