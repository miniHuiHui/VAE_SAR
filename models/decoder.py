import torch
import torch.nn as nn
import torch.nn.functional as F


class EODecoder(nn.Module):
    """EO解码器：从EO latent space重建EO图像"""
    
    def __init__(self, latent_dim=512, image_size=224, channels=3):
        """
        Args:
            latent_dim: 输入latent维度
            image_size: 输出图像尺寸
            channels: 输出通道数
        """
        super(EODecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.channels = channels
        
        # 计算特征图大小
        feature_size = image_size // 32  # 假设有5个下采样层
        
        # 将latent映射到特征图
        self.fc = nn.Linear(latent_dim, 512 * feature_size * feature_size)
        
        # 上采样解码器
        self.decoder = nn.Sequential(
            # 512 -> 256
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 256 -> 128
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 128 -> 64
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 64 -> 32
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            # 32 -> 16
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            # 16 -> 8 (如果image_size=224, 需要调整)
            nn.ConvTranspose2d(16, 8, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            
            # 最后一层
            nn.Conv2d(8, channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()  # 输出范围 [-1, 1]
        )
    
    def forward(self, latent):
        """
        Args:
            latent: EO latent向量 (batch_size, latent_dim)
        Returns:
            reconstructed: 重建的EO图像 (batch_size, channels, H, W)
        """
        batch_size = latent.size(0)
        
        # 映射到特征图
        x = self.fc(latent)
        
        # 重塑为特征图
        feature_size = self.image_size // 32
        x = x.view(batch_size, 512, feature_size, feature_size)
        
        # 解码
        reconstructed = self.decoder(x)
        
        # 调整到目标尺寸
        if reconstructed.size(-1) != self.image_size:
            reconstructed = F.interpolate(
                reconstructed, 
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False
            )
        
        return reconstructed


class ConvDecoder(nn.Module):
    """卷积解码器：更现代的解码器架构"""
    
    def __init__(self, latent_dim=512, base_channels=64, image_size=224):
        super(ConvDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 初始投影
        self.init_conv = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.ReLU(inplace=True)
        )
        
        # 上采样块
        self.up1 = self._make_up_block(256, 128)
        self.up2 = self._make_up_block(128, 64)
        self.up3 = self._make_up_block(64, 32)
        self.up4 = self._make_up_block(32, 16)
        
        # 最终输出
        self.final = nn.Sequential(
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )
    
    def _make_up_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, z):
        batch_size = z.size(0)
        
        x = self.init_conv(z)
        x = x.view(batch_size, 256, 4, 4)
        
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        
        x = self.final(x)
        
        # 调整尺寸
        if x.size(-1) != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), 
                            mode='bilinear', align_corners=False)
        
        return x


class UNetDecoder(nn.Module):
    """U-Net风格的解码器：用于图像重建"""
    
    def __init__(self, latent_dim=512, image_size=224):
        super(UNetDecoder, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 初始层
        self.init = nn.Sequential(
            nn.Linear(latent_dim, 512 * 7 * 7),
            nn.ReLU()
        )
        
        # 解码器主体
        self.decoder = nn.Sequential(
            # 7x7 -> 14x14
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            
            # 14x14 -> 28x28
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            # 28x28 -> 56x56
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # 56x56 -> 112x112
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            # 112x112 -> 224x224
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            
            # 最终卷积
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Tanh()
        )
    
    def forward(self, latent):
        batch_size = latent.size(0)
        
        x = self.init(latent)
        x = x.view(batch_size, 512, 7, 7)
        
        x = self.decoder(x)
        
        return x


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 测试EODecoder
    decoder = EODecoder(latent_dim=512, image_size=224).to(device)
    
    latent = torch.randn(4, 512).to(device)
    
    with torch.no_grad():
        output = decoder(latent)
    
    print(f"Latent shape: {latent.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Parameters: {sum(p.numel() for p in decoder.parameters()):,}")
