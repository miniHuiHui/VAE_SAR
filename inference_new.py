import os
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torch.nn import DataParallel
from PIL import Image

from models.vae_model_new import SAR_EO_VAE
from models.classifier_new import ImageClassifier


def get_test_transforms(image_size=224):
    """获取测试数据变换"""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


class TestDataset(torch.utils.data.Dataset):
    """测试数据集"""
    def __init__(self, test_dir, image_size=224, transform=None):
        self.test_dir = test_dir
        self.image_size = image_size
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.test_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        if self.transform:
            image = self.transform(image=image)['image']
        
        return {
            'sar': image,
            'image_id': img_name.replace('.png', '')
        }


def main():
    parser = argparse.ArgumentParser(description='在测试集上生成预测结果')
    parser.add_argument('--checkpoint', type=str, default='/home/csgrad/cxu26/pbvs1/output/best_model.pth')
    parser.add_argument('--test_dir', type=str, default='/home/csgrad/cxu26/pbvs1/test')
    parser.add_argument('--output', type=str, default='/home/csgrad/cxu26/pbvs1/output/results.csv')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_classes', type=int, default=10)
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 加载配置
    with open('/home/csgrad/cxu26/pbvs1/configs/default.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    model_config = config['model']
    
    # 创建模型
    print("Loading model...")
    vae_model = SAR_EO_VAE(model_config).to(device)
    classifier = ImageClassifier(
        input_dim=512,
        num_classes=args.num_classes,
        dropout=0.3
    ).to(device)
    
    # 加载checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # 检查checkpoint的键
    print(f"Checkpoint keys: {checkpoint.keys()}")
    
    # 加载模型权重 - 需要先包装DataParallel再加载，或者去掉module.前缀
    if 'vae_model' in checkpoint:
        # 去掉module.前缀
        vae_state_dict = {}
        classifier_state_dict = {}
        for key, value in checkpoint['vae_model'].items():
            new_key = key.replace('module.', '')
            vae_state_dict[new_key] = value
        for key, value in checkpoint['classifier'].items():
            new_key = key.replace('module.', '')
            classifier_state_dict[new_key] = value
        
        vae_model.load_state_dict(vae_state_dict)
        classifier.load_state_dict(classifier_state_dict)
    elif 'model_state_dict' in checkpoint:
        vae_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Warning: Unknown checkpoint format, trying direct load...")
        # 去掉module.前缀
        state_dict = {}
        for key, value in checkpoint.items():
            new_key = key.replace('module.', '')
            state_dict[new_key] = value
        vae_model.load_state_dict(state_dict)
    
    # 使用DataParallel
    vae_model = DataParallel(vae_model)
    classifier = DataParallel(classifier)
    
    vae_model.eval()
    classifier.eval()
    
    # 创建测试数据集
    print(f"Loading test data from {args.test_dir}...")
    transform = get_test_transforms(image_size=model_config['image_size'])
    test_dataset = TestDataset(args.test_dir, image_size=model_config['image_size'], transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"Test samples: {len(test_dataset)}")
    
    # 类别索引映射
    # 模型训练时使用的类别顺序（根据dataset.py）
    model_classes = ['box_truck', 'bus', 'flatbed_truck', 'motorcycle', 
                    'pickup_truck', 'pickup_truck_w_trailer', 'sedan', 
                    'semi_w_trailer', 'SUV', 'van']
    
    # 官方benchmark要求的类别顺序
    official_classes = ['sedan', 'SUV', 'pickup_truck', 'van', 'box_truck',
                        'motorcycle', 'flatbed_truck', 'bus', 
                        'pickup_truck_w_trailer', 'semi_w_trailer']
    
    # 建立从模型输出到官方类别的映射
    model_to_official = {model_idx: official_classes.index(model_classes[model_idx]) 
                        for model_idx in range(10)}
    
    # 推理
    results = {
        'image_id': [],
        'class_id': [],
        'score': []
    }
    
    print("Running inference...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            sar = batch['sar'].to(device)
            image_ids = batch['image_id']
            
            # SAR -> Encoder -> Latent -> Decoder -> EO_recon -> Classifier
            eo_recon = vae_model(sar_images=sar, use_sar_encoder=True)
            
            # 分类
            logits, _ = classifier(eo_images=eo_recon, return_ood_score=False)
            
            # 获取softmax概率作为score
            probs = torch.softmax(logits, dim=1)
            scores, preds = torch.max(probs, dim=1)
            
            # 转换模型输出到官方类别ID
            official_preds = torch.tensor([model_to_official[p.item()] for p in preds], device=device)
            
            # 提取纯数字ID (如 "Gotcha16655315" -> "16655315")
            numeric_ids = [int(iid.replace('Gotcha', '')) for iid in image_ids]
            
            results['image_id'].extend(numeric_ids)
            results['class_id'].extend([p.item() for p in official_preds])
            results['score'].extend([s.item() for s in scores])
            
            if batch_idx % 20 == 0:
                print(f"Processed {batch_idx * args.batch_size}/{len(test_dataset)} images")
    
    # 保存结果 - 无空格格式
    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)
    print(f"Results saved to {args.output}")


if __name__ == '__main__':
    main()
