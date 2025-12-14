#!/usr/bin/env python3
"""
linear_eval.py
Enhanced linear evaluation with support for different backbones and configurations

Usage:
python linear_eval_improved.py --checkpoint ./checkpoints_improved/byol_best.pth --backbone resnet18
python linear_eval_improved.py --checkpoints_dir ./checkpoints_improved --backbone resnet18
"""

import os
import argparse
import torch
from torch import nn, optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import csv
import json
import re


def parse_args():
    p = argparse.ArgumentParser(description='Linear Evaluation for BYOL')
    p.add_argument('--checkpoint', type=str, default=None,
                   help='Single checkpoint to evaluate')
    p.add_argument('--checkpoints_dir', type=str, default=None,
                   help='Directory containing multiple checkpoints')
    p.add_argument('--data', type=str, default='./data')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', type=str, 
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--backbone', type=str, default='resnet18',
                   choices=['resnet18', 'resnet50', 'mobilenet_v2'],
                   help='Backbone architecture (should match training)')
    p.add_argument('--output_csv', type=str, default='linear_eval_results.csv')
    return p.parse_args()


def get_dataloaders(data_dir, batch_size, num_workers):
    """Get train and test dataloaders for CIFAR-10"""
    
    # Standard augmentation for training linear classifier
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.491, 0.482, 0.447], 
                           std=[0.247, 0.243, 0.262])
    ])
    
    # No augmentation for test
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.491, 0.482, 0.447],
                           std=[0.247, 0.243, 0.262])
    ])
    
    train = datasets.CIFAR10(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=train_transform
    )
    test = datasets.CIFAR10(
        root=data_dir, 
        train=False, 
        download=True, 
        transform=test_transform
    )
    
    train_loader = DataLoader(
        train, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        pin_memory=True
    )
    test_loader = DataLoader(
        test, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers, 
        pin_memory=True
    )
    
    return train_loader, test_loader


def make_backbone(backbone_name='resnet18'):
    """Create backbone matching training configuration"""
    
    if backbone_name == 'resnet18':
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        feat_dim = 512
    
    elif backbone_name == 'resnet50':
        backbone = models.resnet50(weights=None)
        backbone.fc = nn.Identity()
        feat_dim = 2048
    
    elif backbone_name == 'mobilenet_v2':
        backbone = models.mobilenet_v2(weights=None)
        backbone.classifier = nn.Identity()
        feat_dim = 1280
    
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    
    return backbone, feat_dim


def load_checkpoint_to_backbone(checkpoint_path, backbone, verbose=True):
    """Load BYOL checkpoint into backbone"""
    
    if verbose:
        print(f"Loading checkpoint: {checkpoint_path}")
    
    chk = torch.load(checkpoint_path, map_location='cpu')
    
    # Get state dict
    if 'state_dict' in chk:
        state_dict = chk['state_dict']
    else:
        state_dict = chk
    
    # Extract backbone weights from BYOL model
    backbone_state = {}
    
    for key, value in state_dict.items():
        # Try different prefixes used by BYOL
        if key.startswith('online_encoder.'):
            new_key = key.replace('online_encoder.', '')
            backbone_state[new_key] = value
        elif key.startswith('online_network.'):
            new_key = key.replace('online_network.', '')
            backbone_state[new_key] = value
        elif key.startswith('backbone.'):
            new_key = key.replace('backbone.', '')
            backbone_state[new_key] = value
        elif not any(prefix in key for prefix in ['projector', 'predictor', 'target']):
            # If no recognizable prefix and not projector/predictor, try as-is
            backbone_state[key] = value
    
    # Load with strict=False to ignore missing keys
    missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
    
    if verbose:
        if missing:
            print(f"  Missing keys: {len(missing)}")
        if unexpected:
            print(f"  Unexpected keys: {len(unexpected)}")
        print("  Checkpoint loaded successfully!")
    
    return backbone


def train_linear(backbone, train_loader, test_loader, device, epochs=20, lr=1e-3, feat_dim=512):
    """
    Train and evaluate linear classifier on frozen backbone
    
    Returns:
        best_acc: Best test accuracy achieved
        final_acc: Final test accuracy
    """
    
    # Freeze backbone
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False
    backbone.to(device)
    
    # Linear classifier
    classifier = nn.Linear(feat_dim, 10).to(device)
    
    # Optimizer and loss
    optimizer = optim.Adam(classifier.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    final_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        # Training
        classifier.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        loop = tqdm(train_loader, desc=f"Train Epoch {epoch}/{epochs}", leave=False)
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            
            # Extract features
            with torch.no_grad():
                feats = backbone(imgs)
                if len(feats.shape) > 2:
                    feats = feats.flatten(1)
            
            # Forward
            preds = classifier(feats)
            loss = criterion(preds, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            train_loss += loss.item() * imgs.size(0)
            train_correct += (preds.argmax(1) == labels).sum().item()
            train_total += labels.size(0)
            
            loop.set_postfix(loss=f"{loss.item():.4f}")
        
        train_loss /= train_total
        train_acc = 100.0 * train_correct / train_total
        
        # Evaluation
        classifier.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for imgs, labels in tqdm(test_loader, desc="Eval", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                
                feats = backbone(imgs)
                if len(feats.shape) > 2:
                    feats = feats.flatten(1)
                
                preds = classifier(feats)
                test_correct += (preds.argmax(1) == labels).sum().item()
                test_total += labels.size(0)
        
        test_acc = 100.0 * test_correct / test_total
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        final_acc = test_acc
        
        print(f"Epoch {epoch}/{epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
              f"Test Acc: {test_acc:.2f}% (Best: {best_acc:.2f}%)")
        
        scheduler.step()
    
    return best_acc, final_acc


def extract_epoch(filename):
    """Extract epoch number from checkpoint filename"""
    m = re.search(r"epoch_(\d+)", filename)
    return int(m.group(1)) if m else 0


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    print("="*60)
    print("Linear Evaluation Configuration:")
    print(f"  Backbone: {args.backbone}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Device: {device}")
    print("="*60)
    
    # Get data loaders
    train_loader, test_loader = get_dataloaders(
        args.data, 
        args.batch_size, 
        args.num_workers
    )
    
    # Collect checkpoints
    checkpoints = []
    
    if args.checkpoint:
        checkpoints.append(args.checkpoint)
    
    if args.checkpoints_dir:
        if not os.path.exists(args.checkpoints_dir):
            print(f"Error: Directory {args.checkpoints_dir} does not exist")
            return
        
        for filename in os.listdir(args.checkpoints_dir):
            if filename.endswith('.pth') and filename.startswith('byol_epoch_'):
                checkpoints.append(os.path.join(args.checkpoints_dir, filename))
    
    if not checkpoints:
        print("Error: No checkpoints provided.")
        print("Use --checkpoint or --checkpoints_dir")
        return
    
    # Sort by epoch number
    checkpoints = sorted(checkpoints, key=lambda x: extract_epoch(os.path.basename(x)))
    
    print(f"\nFound {len(checkpoints)} checkpoint(s) to evaluate\n")
    
    # Evaluate each checkpoint
    results = []
    
    for i, chk_path in enumerate(checkpoints, 1):
        print(f"\n[{i}/{len(checkpoints)}] Evaluating: {os.path.basename(chk_path)}")
        print("-" * 60)
        
        # Create fresh backbone
        backbone, feat_dim = make_backbone(args.backbone)
        
        # Load checkpoint
        backbone = load_checkpoint_to_backbone(chk_path, backbone, verbose=True)
        
        # Train linear classifier and evaluate
        best_acc, final_acc = train_linear(
            backbone,
            train_loader,
            test_loader,
            device,
            epochs=args.epochs,
            lr=args.lr,
            feat_dim=feat_dim
        )
        
        print(f"\nResults for {os.path.basename(chk_path)}:")
        print(f"  Best accuracy: {best_acc:.2f}%")
        print(f"  Final accuracy: {final_acc:.2f}%")
        
        results.append({
            'checkpoint': os.path.basename(chk_path),
            'epoch': extract_epoch(os.path.basename(chk_path)),
            'best_accuracy': best_acc,
            'final_accuracy': final_acc
        })
    
    # Save results to CSV
    print("\n" + "="*60)
    print("Evaluation Summary:")
    print("="*60)
    
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, 
            fieldnames=['checkpoint', 'epoch', 'best_accuracy', 'final_accuracy']
        )
        writer.writeheader()
        
        for result in results:
            writer.writerow(result)
            print(f"{result['checkpoint']:30s} | "
                  f"Epoch: {result['epoch']:3d} | "
                  f"Best: {result['best_accuracy']:5.2f}% | "
                  f"Final: {result['final_accuracy']:5.2f}%")
    
    print(f"\nResults saved to: {args.output_csv}")
    
    # Find best checkpoint
    best_result = max(results, key=lambda x: x['best_accuracy'])
    print(f"\nBest checkpoint: {best_result['checkpoint']}")
    print(f"Best accuracy: {best_result['best_accuracy']:.2f}%")


if __name__ == '__main__':
    main()