import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """图像编码器：将图像编码到latent space
    
    输入: 图像 (batch_size, 3, H, W)
    输出: latent向量 (batch_size, latent_dim)
    """
    
    def __init__(self, latent_dim=512, image_size=224):
        super(ImageEncoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # CNN编码器
        self.encoder = nn.Sequential(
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
            
            # 14x14 -> 7x7
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        # 自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 投影到latent space
        self.to_latent = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, latent_dim),
            nn.BatchNorm1d(latent_dim)
        )
        
    def forward(self, images):
        """
        Args:
            images: 图像 (batch_size, 3, H, W)
        Returns:
            latent: latent向量 (batch_size, latent_dim)
        """
        x = self.encoder(images)
        x = self.adaptive_pool(x)
        latent = self.to_latent(x)
        return latent


class SARProjector(nn.Module):
    """SAR投影器：将SAR图像投影到latent space
    
    输入: SAR图像 (batch_size, 3, H, W)
    输出: latent向量 (batch_size, latent_dim)
    """
    
    def __init__(self, latent_dim=512, image_size=224):
        super(SARProjector, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 简单的CNN投影器
        self.projector = nn.Sequential(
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
            
            # 14x14 -> 7x7
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # 自适应池化到固定大小
            nn.AdaptiveAvgPool2d((1, 1)),
            
            # 投影到latent space
            nn.Flatten(),
            nn.Linear(512, latent_dim),
            nn.BatchNorm1d(latent_dim)
        )
        
    def forward(self, sar_images):
        """
        Args:
            sar_images: SAR图像 (batch_size, 3, H, W)
        Returns:
            latent: latent向量 (batch_size, latent_dim)
        """
        return self.projector(sar_images)


class EODecoder(nn.Module):
    """EO解码器：从latent重建EO图像"""
    
    def __init__(self, latent_dim=512, image_size=64):
        super(EODecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 计算初始特征图大小 (encoder经过5层stride=2，输出为image_size/32)
        feature_size = image_size // 32  # 对于64: 2x2, 对于224: 7x7
        
        # 从latent恢复到特征图
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 512 * feature_size * feature_size),
            nn.ReLU(inplace=True)
        )
        
        # 动态构建解码器层数
        layers = []
        in_channels = 512
        
        # 计算需要多少个上采样层
        # 从feature_size上采样到image_size
        # 例如：2->4->8->16->32->64 需要4层 (2->4->8->16->32->64)
        # 但由于ConvTranspose2d的特性，需要的层数可能不同
        # 2 -> 4 (stride2): 1层
        # 4 -> 8: 1层
        # 8 -> 16: 1层
        # 16 -> 32: 1层
        # 32 -> 64: 1层
        # 需要5层才能从2到64
        
        target_sizes = []
        current_size = feature_size
        while current_size < image_size:
            current_size = current_size * 2
            target_sizes.append(current_size)
        
        # 构建解码器 - 固定通道数配置
        # 512 -> 256 -> 128 -> 64 -> 32 -> 3
        channel_schedule = [256, 128, 64, 32]
        
        for i in range(len(target_sizes)):
            if i < len(channel_schedule):
                out_channels = channel_schedule[i]
            else:
                out_channels = 32
            
            layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        
        # 最终输出层
        layers.append(nn.Conv2d(32, 3, kernel_size=3, padding=1))
        layers.append(nn.Tanh())
        
        self.decoder = nn.Sequential(*layers)
        
        # 保存最后一层之前的特征图大小，用于view
        self.feature_size = feature_size
    
    def forward(self, latent):
        """
        Args:
            latent: latent向量 (batch_size, latent_dim)
        Returns:
            eo_recon: 重建的EO图像 (batch_size, 3, image_size, image_size)
        """
        batch_size = latent.size(0)
        
        x = self.from_latent(latent)
        x = x.view(batch_size, 512, self.feature_size, self.feature_size)
        
        x = self.decoder(x)
        
        # 调整尺寸（如果需要）
        if x.size(-1) != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), 
                            mode='bilinear', align_corners=False)
        
        return x


class SAR_EO_VAE(nn.Module):
    """SAR-EO VAE模型：对齐架构
    
    核心思想：两个Encoder + Contrastive Loss对齐
    
    EO Encoder: VAE reconstruction loss
    SAR Encoder: Balanced contrastive loss (与EO对齐)
    
    训练时：EO -> EO_Encoder -> Latent -> Decoder -> 重建EO
            SAR -> SAR_Encoder -> Latent -> 对比学习
    
    测试时：SAR -> SAR_Encoder -> Latent -> Decoder -> 重建EO -> 分类
    """
    
    def __init__(self, config):
        super(SAR_EO_VAE, self).__init__()
        
        self.config = config
        self.latent_dim = config.get('latent_dim', 512)
        self.image_size = config.get('image_size', 224)
        self.num_classes = config.get('num_classes', 10)
        
        # EO编码器：用于VAE重建
        self.eo_encoder = ImageEncoder(
            latent_dim=self.latent_dim,
            image_size=self.image_size
        )
        
        # SAR编码器：通过对比学习与EO对齐
        self.sar_encoder = ImageEncoder(
            latent_dim=self.latent_dim,
            image_size=self.image_size
        )
        
        # EO解码器：Latent -> EO重建
        self.decoder = EODecoder(
            latent_dim=self.latent_dim,
            image_size=self.image_size
        )
    
    def forward(self, eo_images=None, sar_images=None, use_sar_encoder=False, return_latent=False):
        """
        前向传播
        
        Args:
            eo_images: EO图像 (训练时用于重建)
            sar_images: SAR图像 (测试时使用)
            use_sar_encoder: 是否使用SAR编码器
            return_latent: 是否返回latent
        """
        if eo_images is not None and not use_sar_encoder:
            # EO模式：EO -> EO Encoder -> Latent
            latent = self.eo_encoder(eo_images)
        elif sar_images is not None or use_sar_encoder:
            # SAR模式：SAR -> SAR Encoder -> Latent
            if sar_images is None:
                raise ValueError("必须提供sar_images当use_sar_encoder为True时")
            latent = self.sar_encoder(sar_images)
        else:
            raise ValueError("必须提供eo_images或sar_images")
        
        # 解码
        eo_recon = self.decoder(latent)
        
        if return_latent:
            return eo_recon, latent
        return eo_recon
    
    def encode_eo(self, eo_images):
        """编码EO图像"""
        return self.eo_encoder(eo_images)
    
    def encode_sar(self, sar_images):
        """编码SAR图像"""
        return self.sar_encoder(sar_images)
    
    def decode(self, latent):
        """从latent解码到EO"""
        return self.decoder(latent)
    
    def get_aligned_latent(self, eo_images, sar_images):
        """获取对齐的latent（用于对比学习）"""
        eo_latent = self.eo_encoder(eo_images)
        sar_latent = self.sar_encoder(sar_images)
        return eo_latent, sar_latent
    
    def reconstruct_from_sar(self, sar_images):
        """从SAR重建"""
        with torch.no_grad():
            return self.forward(sar_images=sar_images)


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
    
    # 测试训练模式
    eo_images = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad():
        eo_recon, latent = model(eo_images=eo_images, return_latent=True)
    
    print(f"EO input shape: {eo_images.shape}")
    print(f"EO recon shape: {eo_recon.shape}")
    print(f"Latent shape: {latent.shape}")
    
    # 测试测试模式（SAR经过encoder）
    sar_images = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad():
        eo_recon_test = model(sar_images=sar_images, use_sar_encoder=True)
    
    print(f"SAR input shape: {sar_images.shape}")
    print(f"SAR recon shape: {eo_recon_test.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
