#!/usr/bin/env python3
"""
poolformer_train.py
Training script for PoolFormer with configurable pooling and activation

Usage:
    python poolformer_train.py --dataset cifar10 --pooling_type hybrid --activation silu --epochs 200
"""

import os
import argparse
import json
import time
from tqdm import tqdm

import torch
from torch import nn, optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class PoolingLayer(nn.Module):
    """Configurable pooling layer with avg/max/hybrid options"""
    
    def __init__(self, pool_size=3, pooling_type='avg'):
        super().__init__()
        self.pool_size = pool_size
        self.pooling_type = pooling_type
        
        if pooling_type == 'avg':
            self.pool = nn.AvgPool2d(pool_size, stride=1, padding=pool_size//2, count_include_pad=False)
        elif pooling_type == 'max':
            self.pool = nn.MaxPool2d(pool_size, stride=1, padding=pool_size//2)
        elif pooling_type == 'hybrid':
            self.avg_pool = nn.AvgPool2d(pool_size, stride=1, padding=pool_size//2, count_include_pad=False)
            self.max_pool = nn.MaxPool2d(pool_size, stride=1, padding=pool_size//2)
            self.alpha = nn.Parameter(torch.tensor(0.5))
        else:
            raise ValueError(f"Unknown pooling type: {pooling_type}")
    
    def forward(self, x):
        if self.pooling_type == 'hybrid':
            avg_out = self.avg_pool(x)
            max_out = self.max_pool(x)
            return self.alpha * avg_out + (1 - self.alpha) * max_out
        else:
            return self.pool(x)


class PoolFormerBlock(nn.Module):
    """PoolFormer block with configurable pooling and activation"""
    
    def __init__(self, dim, pool_size=3, mlp_ratio=4., drop_path=0., 
                 pooling_type='avg', activation='gelu'):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(1, dim)
        self.token_mixer = PoolingLayer(pool_size, pooling_type)
        
        self.norm2 = nn.GroupNorm(1, dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, mlp_hidden_dim, 1),
            self._get_activation(activation),
            nn.Conv2d(mlp_hidden_dim, dim, 1)
        )
        
        self.drop_path = nn.Identity() if drop_path == 0. else DropPath(drop_path)
    
    def _get_activation(self, activation):
        if activation == 'gelu':
            return nn.GELU()
        elif activation == 'silu':
            return nn.SiLU()
        elif activation == 'relu':
            return nn.ReLU(inplace=True)
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x):
        x = x + self.drop_path(self.token_mixer(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class PoolFormer(nn.Module):
    """
    PoolFormer with configurable pooling and activation
    Lightweight version for CIFAR-10/100 and Tiny-ImageNet
    """
    
    def __init__(self, layers=[2, 2, 6, 2], embed_dims=[64, 128, 320, 512],
                 mlp_ratios=[4, 4, 4, 4], num_classes=10,
                 pooling_type='avg', activation='gelu', drop_path_rate=0.1):
        super().__init__()
        
        self.num_stages = len(layers)
        
        # Patch embedding
        self.patch_embed = nn.Conv2d(3, embed_dims[0], kernel_size=7, stride=4, padding=2)
        
        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]
        
        # Build stages
        self.stages = nn.ModuleList()
        cur = 0
        
        for i in range(self.num_stages):
            # Downsample between stages (except first)
            if i > 0:
                downsample = nn.Sequential(
                    nn.GroupNorm(1, embed_dims[i-1]),
                    nn.Conv2d(embed_dims[i-1], embed_dims[i], kernel_size=3, stride=2, padding=1)
                )
            else:
                downsample = nn.Identity()
            
            # Stack blocks
            blocks = nn.Sequential(*[
                PoolFormerBlock(
                    dim=embed_dims[i],
                    pool_size=3,
                    mlp_ratio=mlp_ratios[i],
                    drop_path=dpr[cur + j],
                    pooling_type=pooling_type,
                    activation=activation
                )
                for j in range(layers[i])
            ])
            
            self.stages.append(nn.Sequential(downsample, blocks))
            cur += layers[i]
        
        # Classifier head
        self.norm = nn.GroupNorm(1, embed_dims[-1])
        self.head = nn.Linear(embed_dims[-1], num_classes)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.GroupNorm):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    def forward_features(self, x):
        x = self.patch_embed(x)
        for stage in self.stages:
            x = stage(x)
        x = self.norm(x)
        x = x.mean([-2, -1])  # Global average pooling
        return x
    
    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


def get_dataloaders(dataset_name, data_dir, batch_size, num_workers):
    """Get dataloaders for different datasets"""
    
    if dataset_name == 'cifar10':
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.2470, 0.2435, 0.2616]
        num_classes = 10
        image_size = 32
        
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)
    
    elif dataset_name == 'cifar100':
        mean = [0.5071, 0.4865, 0.4409]
        std = [0.2673, 0.2564, 0.2762]
        num_classes = 100
        image_size = 32
        
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        train_dataset = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=test_transform)
    
    elif dataset_name == 'tiny_imagenet':
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        num_classes = 200
        image_size = 64
        
        train_transform = transforms.Compose([
            transforms.RandomCrop(64, padding=8),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
        
        train_dataset = datasets.ImageFolder(
            root=os.path.join(data_dir, 'tiny-imagenet-200', 'train'),
            transform=train_transform
        )
        test_dataset = datasets.ImageFolder(
            root=os.path.join(data_dir, 'tiny-imagenet-200', 'val'),
            transform=test_transform
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, test_loader, num_classes


def train_epoch(model, loader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    correct = 0
    total = 0
    
    loop = tqdm(loader, desc=f"Epoch {epoch}")
    
    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        loop.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100.*correct/total:.2f}%"
        )
    
    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """Evaluate model"""
    model.eval()
    
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def parse_args():
    p = argparse.ArgumentParser(description='Train PoolFormer')
    
    # Data
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100', 'tiny_imagenet'])
    p.add_argument('--data', type=str, default='./data')
    
    # Model
    p.add_argument('--pooling_type', type=str, default='avg',
                   choices=['avg', 'max', 'hybrid'])
    p.add_argument('--activation', type=str, default='gelu',
                   choices=['gelu', 'silu', 'relu'])
    
    # Training
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=5e-2)
    p.add_argument('--drop_path', type=float, default=0.1)
    
    # System
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--device', type=str, 
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Logging
    p.add_argument('--exp_name', type=str, default='poolformer')
    p.add_argument('--out_dir', type=str, default='./checkpoints')
    p.add_argument('--save_every', type=int, default=20)
    
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    # Save config
    os.makedirs(args.out_dir, exist_ok=True)
    config_path = os.path.join(args.out_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print("="*70)
    print("PoolFormer Training Configuration:")
    print(f"  Dataset: {args.dataset}")
    print(f"  Pooling: {args.pooling_type}")
    print(f"  Activation: {args.activation}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print("="*70)
    
    # Data
    train_loader, test_loader, num_classes = get_dataloaders(
        args.dataset, args.data, args.batch_size, args.num_workers
    )
    
    # Model
    model = PoolFormer(
        layers=[2, 2, 6, 2],
        embed_dims=[64, 128, 320, 512],
        num_classes=num_classes,
        pooling_type=args.pooling_type,
        activation=args.activation,
        drop_path_rate=args.drop_path
    )
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Logging
    writer = SummaryWriter(log_dir=os.path.join('runs', args.exp_name))
    
    # Training loop
    best_acc = 0.0
    start_time = time.time()
    
    # Save training history
    history = []
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        scheduler.step()
        
        # Logging
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/acc', train_acc, epoch)
        writer.add_scalar('test/loss', test_loss, epoch)
        writer.add_scalar('test/acc', test_acc, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch}/{args.epochs}: "
              f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
              f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.2f}%")
        
        # Save history
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        # Save checkpoint
        is_best = test_acc > best_acc
        if is_best:
            best_acc = test_acc
        
        if epoch % args.save_every == 0 or epoch == args.epochs or is_best:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_acc,
                'config': vars(args)
            }
            
            checkpoint_path = os.path.join(args.out_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, checkpoint_path)
            
            if is_best:
                best_path = os.path.join(args.out_dir, 'checkpoint_best.pth')
                torch.save(checkpoint, best_path)
                print(f"✓ New best model saved: {test_acc:.2f}%")
    
    # Save training history
    history_path = os.path.join(args.out_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    total_time = time.time() - start_time
    print("\n" + "="*70)
    print("Training completed!")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Best test accuracy: {best_acc:.2f}%")
    print("="*70)
    
    writer.close()


if __name__ == '__main__':
    main()