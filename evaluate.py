import os
import argparse
import yaml
import torch
import numpy as np
from tqdm import tqdm

from models import SAR_EO_VAE
from models.classifier import ImOODClassifier
from data.dataset import create_dataloaders
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve
)


def load_checkpoint(checkpoint_path, vae_model, classifier, device):
    """加载检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    vae_model.load_state_dict(checkpoint['vae_state_dict'])
    classifier.load_state_dict(checkpoint['classifier_state_dict'])
    
    return vae_model, classifier


def evaluate_model(model, classifier, data_loader, device, compute_ood=True):
    """评估模型"""
    model.eval()
    classifier.eval()
    
    all_preds = []
    all_labels = []
    all_image_ids = []
    all_ood_scores = []
    all_is_ood = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            sar = batch['sar'].to(device)
            labels = batch['label']
            is_ood = batch['is_ood']
            image_ids = batch['image_id']
            
            # 前向传播
            _, latent = model(sar, return_latent=True)
            
            # 分类
            logits, energy, _ = classifier(latent)
            
            # 获取预测
            _, predicted = logits.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_image_ids.extend(image_ids)
            all_ood_scores.extend(energy.cpu().numpy())
            all_is_ood.extend(is_ood.numpy())
    
    return {
        'preds': np.array(all_preds),
        'labels': np.array(all_labels),
        'image_ids': all_image_ids,
        'ood_scores': np.array(all_ood_scores),
        'is_ood': np.array(all_is_ood)
    }


def compute_classification_metrics(labels, preds, num_classes=10):
    """计算分类指标"""
    # 整体准确率
    accuracy = accuracy_score(labels, preds)
    
    # 每个类别的指标
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), zero_division=0
    )
    
    # 宏平均
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    
    # 加权平均
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )
    
    return {
        'accuracy': accuracy,
        'per_class': {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        },
        'macro': {
            'precision': macro_precision,
            'recall': macro_recall,
            'f1': macro_f1
        },
        'weighted': {
            'precision': weighted_precision,
            'recall': weighted_recall,
            'f1': weighted_f1
        }
    }


def compute_ood_detection_metrics(ood_scores, is_ood):
    """计算OOD检测指标"""
    # is_ood: 1=OOD, 0=ID
    # ood_scores: 能量分数，高=更可能是OOD
    
    # AUROC
    try:
        auroc = roc_auc_score(is_ood, ood_scores)
    except:
        auroc = 0.0
    
    # FPR@95%TPR
    if len(np.unique(is_ood)) > 1:
        fpr, tpr, thresholds = roc_curve(is_ood, ood_scores)
        idx = np.argmin(np.abs(tpr - 0.95))
        fpr95 = fpr[idx] if len(fpr) > 0 else 1.0
    else:
        fpr95 = 1.0
    
    # AUPR
    from sklearn.metrics import average_precision_score
    try:
        aupr = average_precision_score(is_ood, ood_scores)
    except:
        aupr = 0.0
    
    return {
        'auroc': auroc,
        'fpr95': fpr95,
        'aupr': aupr
    }


def print_metrics(cls_metrics, ood_metrics):
    """打印评估指标"""
    print("\n" + "="*50)
    print("Classification Metrics")
    print("="*50)
    print(f"Overall Accuracy: {cls_metrics['accuracy']*100:.2f}%")
    print(f"\nMacro Average:")
    print(f"  Precision: {cls_metrics['macro']['precision']*100:.2f}%")
    print(f"  Recall: {cls_metrics['macro']['recall']*100:.2f}%")
    print(f"  F1: {cls_metrics['macro']['f1']*100:.2f}%")
    print(f"\nWeighted Average:")
    print(f"  Precision: {cls_metrics['weighted']['precision']*100:.2f}%")
    print(f"  Recall: {cls_metrics['weighted']['recall']*100:.2f}%")
    print(f"  F1: {cls_metrics['weighted']['f1']*100:.2f}%")
    
    print("\n" + "="*50)
    print("OOD Detection Metrics")
    print("="*50)
    print(f"AUROC: {ood_metrics['auroc']*100:.2f}%")
    print(f"FPR@95%TPR: {ood_metrics['fpr95']*100:.2f}%")
    print(f"AUPR: {ood_metrics['aupr']*100:.2f}%")


def evaluate(args):
    """评估主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # 加载数据
    print('Loading data...')
    train_loader, val_loader, test_loader, class_weights = create_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=config.get('image_size', 224),
        label_csv=os.path.join(args.data_dir, 'MAVIC_labels.csv')
    )
    
    # 创建模型
    print('Creating model...')
    vae_model = SAR_EO_VAE(config).to(device)
    
    classifier = ImOODClassifier(
        input_dim=config.get('latent_dim', 512),
        num_classes=config.get('num_classes', 10),
        energy_temperature=1.0
    ).to(device)
    
    # 加载检查点
    if args.checkpoint:
        print(f'Loading checkpoint from {args.checkpoint}')
        vae_model, classifier = load_checkpoint(args.checkpoint, vae_model, classifier, device)
    
    # 评估验证集
    if args.split == 'val' or args.split == 'all':
        print("\n" + "="*50)
        print("Evaluating on Validation Set")
        print("="*50)
        val_results = evaluate_model(vae_model, classifier, val_loader, device)
        
        # 计算分类指标（排除OOD样本）
        id_mask = val_results['is_ood'] == 0
        if id_mask.sum() > 0:
            cls_metrics = compute_classification_metrics(
                val_results['labels'][id_mask],
                val_results['preds'][id_mask],
                num_classes=config.get('num_classes', 10)
            )
        else:
            cls_metrics = {'accuracy': 0, 'macro': {}, 'weighted': {}}
        
        # 计算OOD检测指标
        ood_metrics = compute_ood_detection_metrics(
            val_results['ood_scores'],
            val_results['is_ood']
        )
        
        print_metrics(cls_metrics, ood_metrics)
        
        # 保存验证结果
        np.savez(
            os.path.join(args.output_dir, 'val_results.npz'),
            preds=val_results['preds'],
            labels=val_results['labels'],
            image_ids=val_results['image_ids'],
            ood_scores=val_results['ood_scores'],
            is_ood=val_results['is_ood']
        )
    
    # 评估测试集
    if args.split == 'test' or args.split == 'all':
        print("\n" + "="*50)
        print("Evaluating on Test Set")
        print("="*50)
        test_results = evaluate_model(vae_model, classifier, test_loader, device, compute_ood=False)
        
        # 保存测试结果
        np.savez(
            os.path.join(args.output_dir, 'test_results.npz'),
            preds=test_results['preds'],
            image_ids=test_results['image_ids']
        )
        
        print(f"Saved test predictions to {args.output_dir}/test_results.npz")


def main():
    parser = argparse.ArgumentParser(description='Evaluate SAR-EO VAE with OOD detection')
    parser.add_argument('--data_dir', type=str, default='/home/csgrad/cxu26/pbvs1',
                        help='Data directory')
    parser.add_argument('--output_dir', type=str, default='/home/csgrad/cxu26/pbvs1/output',
                        help='Output directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='/home/csgrad/cxu26/pbvs1/configs/default.yaml',
                        help='Config file path')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test', 'all'],
                        help='Which split to evaluate')
    
    args = parser.parse_args()
    
    evaluate(args)


if __name__ == '__main__':
    main()
