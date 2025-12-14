#!/usr/bin/env python3
"""
byol_train.py
Enhanced BYOL training with:
- Lighter augmentations with sensitivity analysis
- Support for lightweight backbones (ResNet18, MobileNetV2)
- Configurable EMA decay and projector/predictor architecture
- Efficient training for small datasets

Usage:
python byol_train_improved.py --resnet resnet18 --epochs 50 --aug_strength light --tau 0.996
"""

import os
import argparse
from tqdm import tqdm
import time
import json
import torch
from torch import nn, optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


class AugmentationConfig:
    """Configurable augmentation strengths"""
    
    @staticmethod
    def get_transforms(image_size=32, strength='medium'):
        """
        Get augmentation transforms with different strengths
        Args:
            strength: 'light', 'medium', 'strong'
        """
        base_transforms = [
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip()
        ]
        
        if strength == 'light':
            # Minimal augmentation - faster, less aggressive
            aug_transforms = [
                transforms.RandomApply([
                    transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
                ], p=0.5),
                transforms.ToTensor()
            ]
        elif strength == 'medium':
            # Balanced augmentation
            aug_transforms = [
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.7),
                transforms.RandomGrayscale(p=0.2),
                transforms.ToTensor()
            ]
        elif strength == 'strong':
            # Heavy augmentation - original BYOL style
            aug_transforms = [
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.ToTensor()
            ]
        else:
            raise ValueError(f"Unknown augmentation strength: {strength}")
        
        return transforms.Compose(base_transforms + aug_transforms)


class CustomBYOL(nn.Module):
    """
    Custom BYOL implementation with configurable projector/predictor
    and EMA decay rate
    """
    
    def __init__(
        self,
        backbone,
        image_size=32,
        projection_size=256,
        projection_hidden_size=2048,
        predictor_hidden_size=512,
        moving_average_decay=0.996,
        projector_layers=2,
        predictor_layers=2
    ):
        super().__init__()
        
        self.online_encoder = backbone
        self.target_encoder = self._get_target_encoder()
        
        # Get feature dimension from backbone
        with torch.no_grad():
            # FIX: ensure dummy input matches encoder device (CPU/GPU)
            device = next(self.online_encoder.parameters()).device
            dummy_input = torch.randn(2, 3, image_size, image_size).to(device)
        
            features = self.online_encoder(dummy_input)
            if len(features.shape) > 2:
                features = features.flatten(1)
            feature_dim = features.shape[1]

        
        # Configurable projector (online)
        self.projector = self._build_mlp(
            feature_dim, 
            projection_hidden_size, 
            projection_size,
            num_layers=projector_layers
        )
        
        # Configurable predictor
        self.predictor = self._build_mlp(
            projection_size,
            predictor_hidden_size,
            projection_size,
            num_layers=predictor_layers
        )
        
        # Target projector (no predictor in target)
        self.target_projector = self._build_mlp(
            feature_dim,
            projection_hidden_size,
            projection_size,
            num_layers=projector_layers
        )
        
        self.tau = moving_average_decay
        self._init_target_network()
    
    def _build_mlp(self, input_dim, hidden_dim, output_dim, num_layers=2):
        """Build MLP with configurable depth"""
        layers = []
        
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU(inplace=True))
            
            layers.append(nn.Linear(hidden_dim, output_dim))
        
        return nn.Sequential(*layers)
    
    def _get_target_encoder(self):
        """Create target encoder as a deepcopy of online encoder"""
        import copy
        target = copy.deepcopy(self.online_encoder)
        for p in target.parameters():
            p.requires_grad = False
        return target

    def _init_target_network(self):
        """Initialize target networks with EMA disabled gradients"""
        self.target_encoder.load_state_dict(self.online_encoder.state_dict())
        self.target_projector.load_state_dict(self.projector.state_dict())

        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False    
    
    @torch.no_grad()
    def update_target_network(self):
        """Update target network with EMA"""
        for online_params, target_params in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            target_params.data = (
                self.tau * target_params.data + 
                (1 - self.tau) * online_params.data
            )
        
        for online_params, target_params in zip(
            self.projector.parameters(),
            self.target_projector.parameters()
        ):
            target_params.data = (
                self.tau * target_params.data + 
                (1 - self.tau) * online_params.data
            )
    
    def forward(self, x1, x2):
        """
        Forward pass with two augmented views
        Args:
            x1, x2: Two augmented views of the same image
        Returns:
            loss: BYOL loss
        """
        # Online network
        online_feat1 = self.online_encoder(x1)
        online_feat2 = self.online_encoder(x2)
        
        if len(online_feat1.shape) > 2:
            online_feat1 = online_feat1.flatten(1)
            online_feat2 = online_feat2.flatten(1)
        
        online_proj1 = self.projector(online_feat1)
        online_proj2 = self.projector(online_feat2)
        
        online_pred1 = self.predictor(online_proj1)
        online_pred2 = self.predictor(online_proj2)
        
        # Target network
        with torch.no_grad():
            target_feat1 = self.target_encoder(x1)
            target_feat2 = self.target_encoder(x2)
            
            if len(target_feat1.shape) > 2:
                target_feat1 = target_feat1.flatten(1)
                target_feat2 = target_feat2.flatten(1)
            
            target_proj1 = self.target_projector(target_feat1)
            target_proj2 = self.target_projector(target_feat2)
        
        # Loss computation (symmetric)
        loss1 = self._loss_fn(online_pred1, target_proj2.detach())
        loss2 = self._loss_fn(online_pred2, target_proj1.detach())
        
        return (loss1 + loss2).mean()
    
    def _loss_fn(self, x, y):
        """Normalized MSE loss"""
        x = nn.functional.normalize(x, dim=-1, p=2)
        y = nn.functional.normalize(y, dim=-1, p=2)
        return 2 - 2 * (x * y).sum(dim=-1)


class TwoAugDataset(torch.utils.data.Dataset):
    """Dataset wrapper that returns two augmented views"""
    
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        # Apply transform twice for two views
        view1 = self.transform(img)
        view2 = self.transform(img)
        return view1, view2


def get_dataloaders(data_dir, batch_size, num_workers, image_size, aug_strength):
    # Get base dataset without transform
    base_dataset = datasets.CIFAR10(
        root=data_dir, 
        train=True, 
        download=True, 
        transform=None
    )
    
    # Wrap with two-augmentation dataset
    transform = AugmentationConfig.get_transforms(image_size, aug_strength)
    train_dataset = TwoAugDataset(base_dataset, transform)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        pin_memory=True,
        drop_last=True  # For batch norm stability
    )
    
    return train_loader


def make_backbone(backbone_name='resnet18', pretrained=False):
    """Create lightweight backbones"""
    
    if backbone_name == 'resnet18':
        backbone = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone.fc = nn.Identity()
    
    elif backbone_name == 'resnet50':
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        backbone.fc = nn.Identity()
    
    elif backbone_name == 'mobilenet_v2':
        backbone = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        )
        # MobileNetV2 uses classifier, replace with identity
        backbone.classifier = nn.Identity()
    
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    
    return backbone


def save_checkpoint(state, out_dir, epoch, is_best=False):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"byol_epoch_{epoch}.pth")
    torch.save(state, path)
    
    if is_best:
        best_path = os.path.join(out_dir, "byol_best.pth")
        torch.save(state, best_path)
        print(f"Saved best checkpoint: {best_path}")
    
    return path


def parse_args():
    p = argparse.ArgumentParser(description='BYOL Training with Improvements')
    
    # Data & Training
    p.add_argument('--data', type=str, default='./data')
    p.add_argument('--epochs', type=int, default=50, 
                   help='Number of epochs (reduced for efficiency)')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-6)
    
    # Architecture
    p.add_argument('--backbone', type=str, default='resnet18',
                   choices=['resnet18', 'resnet50', 'mobilenet_v2'],
                   help='Backbone architecture')
    p.add_argument('--pretrained', action='store_true',
                   help='Use ImageNet pretrained weights')
    
    # BYOL Hyperparameters
    p.add_argument('--tau', type=float, default=0.996,
                   help='EMA decay rate (0.99-0.999)')
    p.add_argument('--projection_size', type=int, default=256)
    p.add_argument('--projection_hidden', type=int, default=2048)
    p.add_argument('--predictor_hidden', type=int, default=512)
    p.add_argument('--projector_layers', type=int, default=2,
                   help='Number of layers in projector')
    p.add_argument('--predictor_layers', type=int, default=2,
                   help='Number of layers in predictor')
    
    # Augmentation
    p.add_argument('--aug_strength', type=str, default='medium',
                   choices=['light', 'medium', 'strong'],
                   help='Augmentation strength')
    
    # System
    p.add_argument('--image_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--exp_name', type=str, default='byol_improved')
    p.add_argument('--out_dir', type=str, default='./checkpoints_improved')
    p.add_argument('--device', type=str, 
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--log_interval', type=int, default=50)
    p.add_argument('--save_every', type=int, default=10)
    
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    
    # Save config
    config_path = os.path.join(args.out_dir, 'config.json')
    os.makedirs(args.out_dir, exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print("="*60)
    print("BYOL Training Configuration:")
    print(f"  Backbone: {args.backbone}")
    print(f"  Augmentation: {args.aug_strength}")
    print(f"  EMA decay (τ): {args.tau}")
    print(f"  Projector layers: {args.projector_layers}")
    print(f"  Predictor layers: {args.predictor_layers}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print("="*60)
    
    # Dataloaders
    train_loader = get_dataloaders(
        args.data, 
        args.batch_size, 
        args.num_workers, 
        args.image_size,
        args.aug_strength
    )
    
    # Backbone
    backbone = make_backbone(args.backbone, args.pretrained)
    backbone.to(device)
    
    # BYOL model
    model = CustomBYOL(
        backbone,
        image_size=args.image_size,
        projection_size=args.projection_size,
        projection_hidden_size=args.projection_hidden,
        predictor_hidden_size=args.predictor_hidden,
        moving_average_decay=args.tau,
        projector_layers=args.projector_layers,
        predictor_layers=args.predictor_layers
    )
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler (cosine decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=args.epochs
    )
    
    # Logging
    writer = SummaryWriter(log_dir=os.path.join('runs', args.exp_name))
    
    global_step = 0
    start_time = time.time()
    best_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        
        loop = tqdm(
            enumerate(train_loader, 1), 
            total=len(train_loader),
            desc=f"Epoch {epoch}/{args.epochs}"
        )
        
        for i, (view1, view2) in loop:
            view1 = view1.to(device)
            view2 = view2.to(device)
            
            loss = model(view1, view2)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Update target network
            model.update_target_network()
            
            epoch_loss += loss.item()
            global_step += 1
            
            if global_step % args.log_interval == 0:
                avg_loss = epoch_loss / i
                writer.add_scalar('train/loss', loss.item(), global_step)
                writer.add_scalar('train/avg_loss', avg_loss, global_step)
                writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], global_step)
                loop.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")
        
        avg_epoch_loss = epoch_loss / len(train_loader)
        writer.add_scalar('epoch/loss', avg_epoch_loss, epoch)
        
        # Update learning rate
        scheduler.step()
        
        loop.close()
        print(f"Epoch {epoch}: avg_loss={avg_epoch_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}")
        
        # Save checkpoint
        is_best = avg_epoch_loss < best_loss
        if is_best:
            best_loss = avg_epoch_loss
        
        if epoch % args.save_every == 0 or epoch == args.epochs or is_best:
            chk = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'loss': avg_epoch_loss,
                'config': vars(args)
            }
            save_checkpoint(chk, args.out_dir, epoch, is_best)
    
    total_time = time.time() - start_time
    print(f"\nTraining finished!")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Best loss: {best_loss:.4f}")
    
    writer.close()


if __name__ == '__main__':
    main()