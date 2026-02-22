import os
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from models import SAR_EO_VAE
from models.classifier import ImOODClassifier
from data.dataset import PBVSDataset, get_transforms


def load_checkpoint(checkpoint_path, vae_model, classifier, device):
    """加载检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    vae_model.load_state_dict(checkpoint['vae_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    return vae_model, classifier


def inference(model, classifier, data_loader, device):
    """推理"""
    model.eval()
    classifier.eval()
    
    results = {
        'image_id': [],
        'class': [],
        'ood_score': [],
        'is_ood': []
    }
    
    # 类别索引到名称的映射
    idx_to_class = {
        0: 'box_truck', 1: 'bus', 2: 'flatbed_truck', 3: 'motorcycle',
        4: 'pickup_truck', 5: 'pickup_truck_w_trailer', 6: 'sedan',
        7: 'semi_w_trailer', 8: 'SUV', 9: 'van'
    }
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Inference'):
            sar = batch['sar'].to(device)
            image_ids = batch['image_id']
            
            # 前向传播
            _, latent = model(sar, return_latent=True)
            
            # 分类
            logits, energy, _ = classifier(latent)
            
            # 获取预测
            probs = torch.softmax(logits, dim=1)
            max_probs, predicted = probs.max(1)
            
            # 保存结果
            for i, img_id in enumerate(image_ids):
                results['image_id'].append(img_id)
                results['class'].append(idx_to_class[predicted[i].item()])
                results['ood_score'].append(energy[i].item())
                # 如果能量分数高于阈值，标记为OOD
                # 阈值需要在验证集上确定
                results['is_ood'].append(0)  # 默认ID，后续根据阈值调整
    
    return results


def find_optimal_threshold(model, classifier, val_loader, device):
    """在验证集上寻找最佳OOD阈值"""
    model.eval()
    classifier.eval()
    
    all_energy = []
    all_is_ood = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Finding threshold'):
            sar = batch['sar'].to(device)
            is_ood = batch['is_ood']
            
            _, latent = model(sar, return_latent=True)
            logits, energy, _ = classifier(latent)
            
            all_energy.extend(energy.cpu().numpy())
            all_is_ood.extend(is_ood.numpy())
    
    all_energy = np.array(all_energy)
    all_is_ood = np.array(all_is_ood)
    
    # 寻找最佳阈值：使用能量分数
    # 能量越高，越可能是OOD
    from sklearn.metrics import roc_curve
    
    fpr, tpr, thresholds = roc_curve(all_is_ood, all_energy)
    
    # 找到FPR=5%时的阈值
    idx = np.argmin(np.abs(tpr - 0.95))
    optimal_threshold = thresholds[idx] if len(thresholds) > 0 else 0
    
    return optimal_threshold


def generate_submission(args):
    """生成提交文件"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建模型
    print('Creating model...')
    vae_model = SAR_EO_VAE(config).to(device)
    
    classifier = ImOODClassifier(
        input_dim=config.get('latent_dim', 512),
        num_classes=config.get('num_classes', 10),
        energy_temperature=1.0
    ).to(device)
    
    # 加载检查点
    print(f'Loading checkpoint from {args.checkpoint}')
    vae_model, classifier = load_checkpoint(args.checkpoint, vae_model, classifier, device)
    
    # 创建测试集数据加载器
    print('Loading test data...')
    test_dataset = PBVSDataset(
        root_dir=args.data_dir,
        split='test',
        transform=get_transforms('test', config.get('image_size', 224))
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    print(f'Test samples: {len(test_dataset)}')
    
    # 如果提供了验证集，寻找最佳阈值
    ood_threshold = args.ood_threshold
    if args.find_threshold and args.val_csv:
        print('Finding optimal OOD threshold...')
        val_dataset = PBVSDataset(
            root_dir=args.data_dir,
            split='val',
            transform=get_transforms('val', config.get('image_size', 224)),
            label_csv=os.path.join(args.data_dir, args.val_csv)
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )
        
        ood_threshold = find_optimal_threshold(vae_model, classifier, val_loader, device)
        print(f'Optimal OOD threshold: {ood_threshold:.4f}')
    
    # 推理
    print('Running inference...')
    results = inference(vae_model, classifier, test_loader, device)
    
    # 应用OOD阈值
    if ood_threshold is not None:
        results['is_ood'] = [1 if score > ood_threshold else 0 for score in results['ood_score']]
    
    # 创建提交DataFrame
    submission_df = pd.DataFrame({
        'image_id': results['image_id'],
        'class': results['class'],
        'ood_flag': results['is_ood']
    })
    
    # 按image_id排序
    submission_df = submission_df.sort_values('image_id')
    
    # 保存提交文件
    submission_path = os.path.join(args.output_dir, 'submission.csv')
    submission_df.to_csv(submission_path, index=False)
    print(f'Saved submission to {submission_path}')
    
    # 打印统计信息
    print(f"\nSubmission statistics:")
    print(f"Total samples: {len(submission_df)}")
    print(f"OOD samples: {submission_df['ood_flag'].sum()}")
    print(f"ID samples: {len(submission_df) - submission_df['ood_flag'].sum()}")
    print(f"\nClass distribution:")
    print(submission_df['class'].value_counts())
    
    # 如果需要，记录详细结果
    if args.save_details:
        details_df = pd.DataFrame({
            'image_id': results['image_id'],
            'class': results['class'],
            'ood_score': results['ood_score'],
            'is_ood': results['is_ood']
        })
        details_df = details_df.sort_values('image_id')
        details_path = os.path.join(args.output_dir, 'submission_details.csv')
        details_df.to_csv(details_path, index=False)
        print(f'Saved detailed results to {details_path}')


def main():
    parser = argparse.ArgumentParser(description='Generate submission for PBVS challenge')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1',
                        help='Data directory')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output',
                        help='Output directory')
    parser.add_argument('--checkpoint', type=str, 
                        default='/home/csgrad/cxu26/pbvs1/output/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='/home/csgrad/cxu26/pbvs1/configs/default.yaml',
                        help='Config file path')
    parser.add_argument('--val_csv', type=str, default='MAVIC_labels.csv',
                        help='Validation CSV file name')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--ood_threshold', type=float, default=None,
                        help='OOD threshold (if not provided, will search)')
    parser.add_argument('--find_threshold', action='store_true',
                        help='Find optimal OOD threshold on validation set')
    parser.add_argument('--save_details', action='store_true',
                        help='Save detailed results with OOD scores')
    
    args = parser.parse_args()
    
    generate_submission(args)


if __name__ == '__main__':
    main()
