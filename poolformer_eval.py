#!/usr/bin/env python3
"""
poolformer_eval.py
Comprehensive evaluation script for PoolFormer checkpoints

Usage:
    python poolformer_eval.py --checkpoints_dir ./checkpoints --dataset cifar10
"""

import os
import argparse
import re
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np


# Import model from training script
from poolformer_train import PoolFormer


def get_test_loader(dataset_name, data_dir, batch_size=128, num_workers=4):
    """Get test dataloader"""
    
    if dataset_name == 'cifar10':
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.2470, 0.2435, 0.2616]
        num_classes = 10
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    
    elif dataset_name == 'cifar100':
        mean = [0.5071, 0.4865, 0.4409]
        std = [0.2673, 0.2564, 0.2762]
        num_classes = 100
        class_names = [f'class_{i}' for i in range(100)]
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform)
    
    elif dataset_name == 'tiny_imagenet':
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        num_classes = 200
        class_names = [f'class_{i}' for i in range(200)]
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        dataset = datasets.ImageFolder(
            root=os.path.join(data_dir, 'tiny-imagenet-200', 'val'),
            transform=transform
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return loader, num_classes, class_names


def load_checkpoint(checkpoint_path, num_classes, device):
    """Load model from checkpoint"""
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get config from checkpoint
    config = checkpoint.get('config', {})
    pooling_type = config.get('pooling_type', 'avg')
    activation = config.get('activation', 'gelu')
    
    # Create model
    model = PoolFormer(
        layers=[2, 2, 6, 2],
        embed_dims=[64, 128, 320, 512],
        num_classes=num_classes,
        pooling_type=pooling_type,
        activation=activation
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, config


def evaluate_model(model, loader, device, compute_confusion=False):
    """
    Evaluate model on test set
    
    Returns:
        accuracy: Top-1 accuracy
        top5_accuracy: Top-5 accuracy (if applicable)
        all_preds: All predictions (if compute_confusion=True)
        all_labels: All true labels (if compute_confusion=True)
    """
    
    correct = 0
    correct_top5 = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            
            # Top-1 accuracy
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Top-5 accuracy
            _, pred_top5 = outputs.topk(5, 1, True, True)
            correct_top5 += pred_top5.eq(labels.view(-1, 1).expand_as(pred_top5)).sum().item()
            
            if compute_confusion:
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
    
    accuracy = 100. * correct / total
    top5_accuracy = 100. * correct_top5 / total
    
    if compute_confusion:
        return accuracy, top5_accuracy, np.array(all_preds), np.array(all_labels)
    else:
        return accuracy, top5_accuracy, None, None


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Plot and save confusion matrix"""
    
    cm = confusion_matrix(y_true, y_pred)
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    
    if len(class_names) <= 20:
        # Show full confusion matrix for small number of classes
        sns.heatmap(cm_normalized, annot=False, fmt='.2f', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
    else:
        # For many classes, show without labels
        sns.heatmap(cm_normalized, annot=False, cmap='Blues')
        plt.xlabel('Predicted Class Index', fontsize=12)
        plt.ylabel('True Class Index', fontsize=12)
    
    plt.title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to: {save_path}")


def extract_epoch(filename):
    """Extract epoch number from checkpoint filename"""
    match = re.search(r'epoch_(\d+)', filename)
    return int(match.group(1)) if match else 0


def evaluate_all_checkpoints(checkpoints_dir, dataset, data_dir, device, output_csv):
    """Evaluate all checkpoints in a directory"""
    
    checkpoints = []
    for filename in os.listdir(checkpoints_dir):
        if filename.endswith('.pth') and 'checkpoint_epoch_' in filename:
            checkpoints.append(os.path.join(checkpoints_dir, filename))
    
    if not checkpoints:
        print(f"No checkpoints found in {checkpoints_dir}")
        return None
    
    # Sort by epoch
    checkpoints = sorted(checkpoints, key=lambda x: extract_epoch(os.path.basename(x)))
    
    print(f"Found {len(checkpoints)} checkpoint(s)")
    
    # Get test loader
    test_loader, num_classes, class_names = get_test_loader(dataset, data_dir)
    
    results = []
    
    for i, ckpt_path in enumerate(checkpoints, 1):
        print(f"\n[{i}/{len(checkpoints)}] Evaluating: {os.path.basename(ckpt_path)}")
        
        # Load model
        model, config = load_checkpoint(ckpt_path, num_classes, device)
        
        # Evaluate
        compute_cm = (i == len(checkpoints))  # Only compute confusion matrix for last checkpoint
        acc, top5_acc, preds, labels = evaluate_model(model, test_loader, device, compute_cm)
        
        epoch = extract_epoch(os.path.basename(ckpt_path))
        
        results.append({
            'checkpoint': os.path.basename(ckpt_path),
            'epoch': epoch,
            'test_acc': acc,
            'top5_acc': top5_acc,
            'pooling_type': config.get('pooling_type', 'N/A'),
            'activation': config.get('activation', 'N/A')
        })
        
        print(f"  Epoch {epoch}: Acc={acc:.2f}%, Top-5={top5_acc:.2f}%")
        
        # Plot confusion matrix for last checkpoint
        if compute_cm and preds is not None:
            cm_path = os.path.join(checkpoints_dir, 'confusion_matrix.png')
            plot_confusion_matrix(labels, preds, class_names, cm_path)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")
    
    # Plot learning curve
    plot_learning_curve(df, checkpoints_dir)
    
    return df


def plot_learning_curve(df, save_dir):
    """Plot learning curve from evaluation results"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Test accuracy over epochs
    ax1 = axes[0]
    ax1.plot(df['epoch'], df['test_acc'], marker='o', linewidth=2, markersize=6, color='#2ca02c')
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Test Accuracy vs Epoch', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    
    # Annotate best accuracy
    best_idx = df['test_acc'].idxmax()
    best_epoch = df.loc[best_idx, 'epoch']
    best_acc = df.loc[best_idx, 'test_acc']
    ax1.annotate(f'Best: {best_acc:.2f}%',
                xy=(best_epoch, best_acc),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # Plot 2: Top-5 accuracy over epochs
    ax2 = axes[1]
    ax2.plot(df['epoch'], df['top5_acc'], marker='s', linewidth=2, markersize=6, color='#ff7f0e')
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Top-5 Accuracy (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Top-5 Accuracy vs Epoch', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    
    curve_path = os.path.join(save_dir, 'learning_curve.png')
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    print(f"Learning curve saved to: {curve_path}")
    plt.close()


def generate_summary_report(df, save_dir):
    """Generate summary report"""
    
    report_path = os.path.join(save_dir, 'evaluation_summary.txt')
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("EVALUATION SUMMARY REPORT\n")
        f.write("="*70 + "\n\n")
        
        # Best checkpoint
        best_idx = df['test_acc'].idxmax()
        best_checkpoint = df.loc[best_idx, 'checkpoint']
        best_epoch = df.loc[best_idx, 'epoch']
        best_acc = df.loc[best_idx, 'test_acc']
        best_top5 = df.loc[best_idx, 'top5_acc']
        
        f.write(f"Best Checkpoint: {best_checkpoint}\n")
        f.write(f"  Epoch: {best_epoch}\n")
        f.write(f"  Test Accuracy: {best_acc:.2f}%\n")
        f.write(f"  Top-5 Accuracy: {best_top5:.2f}%\n\n")
        
        # Final checkpoint
        final_idx = df['epoch'].idxmax()
        final_checkpoint = df.loc[final_idx, 'checkpoint']
        final_epoch = df.loc[final_idx, 'epoch']
        final_acc = df.loc[final_idx, 'test_acc']
        final_top5 = df.loc[final_idx, 'top5_acc']
        
        f.write(f"Final Checkpoint: {final_checkpoint}\n")
        f.write(f"  Epoch: {final_epoch}\n")
        f.write(f"  Test Accuracy: {final_acc:.2f}%\n")
        f.write(f"  Top-5 Accuracy: {final_top5:.2f}%\n\n")
        
        # Configuration
        f.write(f"Configuration:\n")
        f.write(f"  Pooling Type: {df.loc[0, 'pooling_type']}\n")
        f.write(f"  Activation: {df.loc[0, 'activation']}\n\n")
        
        # Statistics
        f.write(f"Statistics:\n")
        f.write(f"  Mean Accuracy: {df['test_acc'].mean():.2f}%\n")
        f.write(f"  Std Accuracy: {df['test_acc'].std():.2f}%\n")
        f.write(f"  Min Accuracy: {df['test_acc'].min():.2f}%\n")
        f.write(f"  Max Accuracy: {df['test_acc'].max():.2f}%\n")
        
        f.write("\n" + "="*70 + "\n")
    
    print(f"Summary report saved to: {report_path}")


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate PoolFormer checkpoints')
    
    p.add_argument('--checkpoints_dir', type=str, required=True,
                   help='Directory containing checkpoints')
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100', 'tiny_imagenet'])
    p.add_argument('--data', type=str, default='./data')
    p.add_argument('--output_csv', type=str, default='eval_results.csv')
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    print("="*70)
    print("PoolFormer Evaluation")
    print("="*70)
    print(f"Checkpoints directory: {args.checkpoints_dir}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {device}")
    print("="*70)
    
    # Evaluate all checkpoints
    df = evaluate_all_checkpoints(
        args.checkpoints_dir,
        args.dataset,
        args.data,
        device,
        args.output_csv
    )
    
    if df is not None:
        # Generate summary report
        generate_summary_report(df, args.checkpoints_dir)
        
        print("\n" + "="*70)
        print("EVALUATION COMPLETED")
        print("="*70)
        print(f"Best accuracy: {df['test_acc'].max():.2f}%")
        print(f"Final accuracy: {df.loc[df['epoch'].idxmax(), 'test_acc']:.2f}%")
        print("="*70)


if __name__ == '__main__':
    main()