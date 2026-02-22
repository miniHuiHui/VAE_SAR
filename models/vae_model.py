import torch
import torch.nn as nn
import torch.nn.functional as F
from .projection import CrossModalProjection
from .decoder import EODecoder


class SAR_EO_VAE(nn.Module):
    """SAR-EO VAE模型：整合投影网络和解码器
    
    架构：
    SAR图像 → 投影网络 → EO Latent → 解码器 → 重建EO
                    ↓
                分类头（后续添加）
    """
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        super(SAR_EO_VAE, self).__init__()
        
        self.config = config
        self.latent_dim = config.get('latent_dim', 512)
        self.image_size = config.get('image_size', 224)
        self.num_classes = config.get('num_classes', 10)
        
        # 投影网络：SAR → EO latent
        self.projection = CrossModalProjection(
            backbone_pretrained=True,
            latent_dim=self.latent_dim,
            freeze_backbone=0
        )
        
        # 解码器：EO latent → EO重建
        self.decoder = EODecoder(
            latent_dim=self.latent_dim,
            image_size=self.image_size,
            channels=3
        )
    
    def forward(self, sar_images, return_latent=False):
        """
        Args:
            sar_images: SAR图像 (batch_size, 3, H, W)
            return_latent: 是否返回latent向量
        Returns:
            eo_recon: 重建的EO图像
            latent: (可选) EO latent向量
        """
        # 投影：SAR → EO latent
        latent = self.projection(sar_images)
        
        # 解码：EO latent → EO重建
        eo_recon = self.decoder(latent)
        
        if return_latent:
            return eo_recon, latent
        return eo_recon
    
    def get_latent(self, sar_images):
        """获取SAR图像的EO latent表示"""
        with torch.no_grad():
            latent = self.projection(sar_images)
        return latent
    
    def reconstruct(self, sar_images):
        """重建EO图像"""
        with torch.no_grad():
            eo_recon = self.forward(sar_images)
        return eo_recon


class VAEWithClassifier(nn.Module):
    """带分类头的VAE模型"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        super(VAEWithClassifier, self).__init__()
        
        self.config = config
        self.latent_dim = config.get('latent_dim', 512)
        
        # 基础VAE
        self.vae = SAR_EO_VAE(config)
        
        # 分类头（后续实现）
        self.classifier = None
    
    def forward(self, sar_images):
        """前向传播"""
        # 获取latent
        latent = self.vae.projection(sar_images)
        
        # 重建EO
        eo_recon = self.vae.decoder(latent)
        
        # 分类
        if self.classifier is not None:
            class_logits = self.classifier(latent)
        else:
            class_logits = None
        
        return {
            'eo_recon': eo_recon,
            'latent': latent,
            'class_logits': class_logits
        }
    
    def set_classifier(self, classifier):
        """设置分类头"""
        self.classifier = classifier


if __name__ == '__main__':
    # 测试
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    config = {
        'latent_dim': 512,
        'image_size': 224,
        'num_classes': 10
    }
    
    # 创建模型
    model = SAR_EO_VAE(config).to(device)
    
    # 测试输入
    sar_images = torch.randn(4, 3, 224, 224).to(device)
    
    with torch.no_grad():
        eo_recon, latent = model(sar_images, return_latent=True)
    
    print(f"SAR input shape: {sar_images.shape}")
    print(f"EO recon shape: {eo_recon.shape}")
    print(f"Latent shape: {latent.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
