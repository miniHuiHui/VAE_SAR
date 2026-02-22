import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.utils.class_weight import compute_class_weight


class PBVSDataset(Dataset):
    """PBVS数据集：支持SAR-EO配对训练"""
    
    def __init__(self, root_dir, split='train', transform=None, label_csv=None):
        """
        Args:
            root_dir: 数据根目录
            split: 'train', 'val', 或 'test'
            transform: 数据增强
            label_csv: 标签CSV文件路径（val/test需要）
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # 类别映射
        self.classes = [
            'box_truck', 'bus', 'flatbed_truck', 'motorcycle', 
            'pickup_truck', 'pickup_truck_w_trailer', 'sedan', 
            'semi_w_trailer', 'SUV', 'van'
        ]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 加载数据
        if split == 'train':
            self.samples = self._load_train_data()
        else:
            self.samples = self._load_val_test_data(label_csv)
    
    def _load_train_data(self):
        """加载训练数据：SAR-EO配对"""
        samples = []
        sar_dir = os.path.join(self.root_dir, 'train', 'SAR_Train')
        eo_dir = os.path.join(self.root_dir, 'train', 'EO_Train')
        
        for class_name in self.classes:
            sar_class_dir = os.path.join(sar_dir, class_name)
            eo_class_dir = os.path.join(eo_dir, class_name)
            
            if os.path.exists(sar_class_dir) and os.path.exists(eo_class_dir):
                for img_name in os.listdir(sar_class_dir):
                    if img_name.endswith('.png'):
                        sar_path = os.path.join(sar_class_dir, img_name)
                        eo_path = os.path.join(eo_class_dir, img_name)
                        if os.path.exists(eo_path):
                            samples.append({
                                'sar_path': sar_path,
                                'eo_path': eo_path,
                                'label': self.class_to_idx[class_name],
                                'class_name': class_name,
                                'is_ood': 0  # 训练集都是ID样本
                            })
        
        return samples
    
    def _load_val_test_data(self, label_csv):
        """加载验证/测试数据"""
        samples = []
        
        if self.split == 'val':
            val_dir = os.path.join(self.root_dir, 'val')
            
            # 读取标签
            if label_csv and os.path.exists(label_csv):
                df = pd.read_csv(label_csv)
                label_dict = dict(zip(df['image_id'], df['class']))
                ood_flag_dict = dict(zip(df['image_id'], df['OOD_flag']))
            else:
                label_dict = {}
                ood_flag_dict = {}
            
            for img_name in os.listdir(val_dir):
                if img_name.endswith('.png'):
                    img_id = img_name.replace('.png', '')
                    sar_path = os.path.join(val_dir, img_name)
                    
                    class_name = label_dict.get(img_id, 'unknown')
                    is_ood = ood_flag_dict.get(img_id, 1)  # 默认OOD
                    
                    if class_name in self.class_to_idx:
                        label = self.class_to_idx[class_name]
                    else:
                        label = -1  # 未知类别
                        is_ood = 1  # 设为OOD
                    
                    samples.append({
                        'sar_path': sar_path,
                        'eo_path': None,  # val/test没有EO
                        'label': label,
                        'class_name': class_name,
                        'is_ood': is_ood,
                        'image_id': img_id
                    })
        
        elif self.split == 'test':
            test_dir = os.path.join(self.root_dir, 'test')
            
            for img_name in os.listdir(test_dir):
                if img_name.endswith('.png'):
                    img_id = img_name.replace('.png', '')
                    sar_path = os.path.join(test_dir, img_name)
                    
                    samples.append({
                        'sar_path': sar_path,
                        'eo_path': None,
                        'label': -1,  # 测试集没有标签
                        'class_name': 'unknown',
                        'is_ood': -1,  # 未知
                        'image_id': img_id
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载SAR图像
        try:
            sar_img = Image.open(sample['sar_path']).convert('RGB')
        except Exception:
            # 如果加载失败，创建一个黑色图像
            sar_img = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # 加载EO图像（训练时需要）
        eo_img = None
        if sample['eo_path'] and os.path.exists(sample['eo_path']):
            try:
                eo_img = Image.open(sample['eo_path']).convert('RGB')
            except Exception:
                eo_img = None
        
        # 应用变换
        if self.transform:
            sar_img = apply_transform(self.transform, sar_img)
            if eo_img:
                eo_img = apply_transform(self.transform, eo_img)
            else:
                # 如果没有EO图像，创建一个全零tensor
                eo_img = torch.zeros(3, self.transform.transforms[0].height, self.transform.transforms[0].width)
        
        return {
            'sar': sar_img,
            'eo': eo_img,
            'label': sample['label'],
            'is_ood': sample['is_ood'],
            'image_id': sample.get('image_id', ''),
            'class_name': sample.get('class_name', '')
        }


class PBVSDatasetInMemory(Dataset):
    """PBVS数据集：预加载到内存中以提高GPU利用率"""
    
    def __init__(self, root_dir, split='train', transform=None, label_csv=None, image_size=64):
        """
        Args:
            root_dir: 数据根目录
            split: 'train', 'val', 或 'test'
            transform: 数据增强
            label_csv: 标签CSV文件路径（val/test需要）
            image_size: 图像大小
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.image_size = image_size
        
        # 类别映射
        self.classes = [
            'box_truck', 'bus', 'flatbed_truck', 'motorcycle', 
            'pickup_truck', 'pickup_truck_w_trailer', 'sedan', 
            'semi_w_trailer', 'SUV', 'van'
        ]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # 加载数据索引
        if split == 'train':
            self.samples = self._load_train_data()
        else:
            self.samples = self._load_val_test_data(label_csv)
        
        # 预加载所有数据到内存
        print(f"Preloading {len(self.samples)} {split} samples to memory...")
        self.sar_data = []
        self.eo_data = []
        self.labels = []
        self.is_ood = []
        
        for i, sample in enumerate(self.samples):
            if i % 10000 == 0:
                print(f"  Loaded {i}/{len(self.samples)} samples...")
            
            # 加载SAR图像
            try:
                sar_img = Image.open(sample['sar_path']).convert('RGB')
                sar_img = sar_img.resize((self.image_size, self.image_size), Image.BILINEAR)
                sar_np = np.array(sar_img)
            except Exception:
                sar_np = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            
            # 加载EO图像
            eo_np = None
            if sample['eo_path'] and os.path.exists(sample['eo_path']):
                try:
                    eo_img = Image.open(sample['eo_path']).convert('RGB')
                    eo_img = eo_img.resize((self.image_size, self.image_size), Image.BILINEAR)
                    eo_np = np.array(eo_img)
                except Exception:
                    eo_np = None
            
            # 应用变换
            if self.transform:
                sar_tensor = self.transform(image=sar_np)['image']
                if eo_np is not None:
                    eo_tensor = self.transform(image=eo_np)['image']
                else:
                    eo_tensor = torch.zeros(3, self.image_size, self.image_size)
            else:
                sar_tensor = torch.from_numpy(sar_np).permute(2, 0, 1).float() / 255.0
                if eo_np is not None:
                    eo_tensor = torch.from_numpy(eo_np).permute(2, 0, 1).float() / 255.0
                else:
                    eo_tensor = torch.zeros(3, self.image_size, self.image_size)
            
            self.sar_data.append(sar_tensor)
            self.eo_data.append(eo_tensor)
            self.labels.append(sample['label'])
            self.is_ood.append(sample['is_ood'])
        
        print(f"  Done! Preloaded {len(self.samples)} samples.")
    
    def _load_train_data(self):
        """加载训练数据索引：SAR-EO配对"""
        samples = []
        sar_dir = os.path.join(self.root_dir, 'train', 'SAR_Train')
        eo_dir = os.path.join(self.root_dir, 'train', 'EO_Train')
        
        for class_name in self.classes:
            sar_class_dir = os.path.join(sar_dir, class_name)
            eo_class_dir = os.path.join(eo_dir, class_name)
            
            if os.path.exists(sar_class_dir) and os.path.exists(eo_class_dir):
                for img_name in os.listdir(sar_class_dir):
                    if img_name.endswith('.png'):
                        sar_path = os.path.join(sar_class_dir, img_name)
                        eo_path = os.path.join(eo_class_dir, img_name)
                        if os.path.exists(eo_path):
                            samples.append({
                                'sar_path': sar_path,
                                'eo_path': eo_path,
                                'label': self.class_to_idx[class_name],
                                'class_name': class_name,
                                'is_ood': 0
                            })
        
        return samples
    
    def _load_val_test_data(self, label_csv):
        """加载验证/测试数据索引"""
        samples = []
        
        if self.split == 'val':
            val_dir = os.path.join(self.root_dir, 'val')
            
            if label_csv and os.path.exists(label_csv):
                df = pd.read_csv(label_csv)
                label_dict = dict(zip(df['image_id'], df['class']))
                ood_flag_dict = dict(zip(df['image_id'], df['OOD_flag']))
            else:
                label_dict = {}
                ood_flag_dict = {}
            
            if os.path.exists(val_dir):
                for img_name in os.listdir(val_dir):
                    if img_name.endswith('.png'):
                        sar_path = os.path.join(val_dir, img_name)
                        image_id = img_name.replace('.png', '')
                        
                        if image_id in label_dict:
                            class_name = label_dict[image_id]
                            label = self.class_to_idx.get(class_name, -1)
                            is_ood = ood_flag_dict.get(image_id, 1)
                        else:
                            label = -1
                            is_ood = 1
                        
                        samples.append({
                            'sar_path': sar_path,
                            'eo_path': None,
                            'label': label,
                            'class_name': class_name if image_id in label_dict else 'unknown',
                            'is_ood': is_ood,
                            'image_id': image_id
                        })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return {
            'sar': self.sar_data[idx],
            'eo': self.eo_data[idx],
            'label': self.labels[idx],
            'is_ood': self.is_ood[idx]
        }


def apply_transform(transform, img):
    """应用变换的辅助函数"""
    if transform is None:
        return img
    # 如果已经是tensor，直接返回
    if isinstance(img, torch.Tensor):
        return img
    # 转换为numpy array并应用transform
    return transform(image=np.array(img))['image']


def get_transforms(split='train', image_size=224):
    """获取数据增强变换 - 简化版本以提高速度"""
    
    if split == 'train':
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


def get_class_weights(dataset):
    """计算类别权重用于处理长尾分布"""
    labels = [s['label'] for s in dataset.samples]
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(root_dir, batch_size=32, image_size=224, label_csv=None, val_batch_size=None, use_in_memory=False):
    """创建数据加载器
    
    Args:
        root_dir: 数据根目录
        batch_size: 训练batch size
        image_size: 图像大小
        label_csv: 标签CSV文件路径
        val_batch_size: 验证batch size（如果为None则使用batch_size）
        use_in_memory: 是否将数据预加载到内存
    """
    
    if val_batch_size is None:
        val_batch_size = batch_size
    
    # 选择使用内存数据集还是磁盘数据集
    # 注意：内存数据集需要大量内存（>500GB），对于大数据集不建议使用
    DatasetClass = PBVSDatasetInMemory if use_in_memory else PBVSDataset
    
    # 训练集
    if use_in_memory:
        train_dataset = DatasetClass(
            root_dir=root_dir,
            split='train',
            transform=get_transforms('train', image_size),
            label_csv=label_csv,
            image_size=image_size
        )
    else:
        train_dataset = DatasetClass(
            root_dir=root_dir,
            split='train',
            transform=get_transforms('train', image_size),
            label_csv=label_csv
        )
    
    # 验证集
    if use_in_memory:
        val_dataset = DatasetClass(
            root_dir=root_dir,
            split='val',
            transform=get_transforms('val', image_size),
            label_csv=label_csv,
            image_size=image_size
        )
    else:
        val_dataset = DatasetClass(
            root_dir=root_dir,
            split='val',
            transform=get_transforms('val', image_size),
            label_csv=label_csv
        )
    
    # 测试集
    if use_in_memory:
        test_dataset = DatasetClass(
            root_dir=root_dir,
            split='test',
            transform=get_transforms('test', image_size),
            label_csv=label_csv,
            image_size=image_size
        )
    else:
        test_dataset = DatasetClass(
            root_dir=root_dir,
            split='test',
            transform=get_transforms('test', image_size),
            label_csv=label_csv
        )
    
    # 计算类别权重
    class_weights = get_class_weights(train_dataset)
    
    # 优化数据加载
    # 使用多个workers并行加载数据，prefetch_factor预取多个batch
    num_workers = min(8, os.cpu_count() or 4)
    prefetch_factor = 4
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, 
        prefetch_factor=prefetch_factor, persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=val_batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        prefetch_factor=prefetch_factor, persistent_workers=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        prefetch_factor=prefetch_factor, persistent_workers=True
    )
    
    return train_loader, val_loader, test_loader, class_weights


if __name__ == '__main__':
    # 测试数据加载
    root_dir = '/home/csgrad/cxu26/pbvs1'
    label_csv = os.path.join(root_dir, 'MAVIC_labels.csv')
    
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        root_dir, batch_size=8, label_csv=label_csv
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Class weights: {class_weights}")
    
    # 测试一个batch
    batch = next(iter(train_loader))
    print(f"SAR shape: {batch['sar'].shape}")
    print(f"EO shape: {batch['eo'].shape}")
    print(f"Labels: {batch['label']}")
