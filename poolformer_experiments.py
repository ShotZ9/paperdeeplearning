#!/usr/bin/env python3
"""
poolformer_experiments.py
Comprehensive experiment suite for PoolFormer ablation study and evaluation

Usage:
    # Run ablation study on CIFAR-10
    python poolformer_experiments.py --experiment ablation --dataset cifar10 --epochs 200
    
    # Run extended training comparison
    python poolformer_experiments.py --experiment extended --dataset cifar10 --epochs 200
    
    # Multi-dataset evaluation
    python poolformer_experiments.py --experiment multi_dataset --epochs 200
    
    # Run all experiments
    python poolformer_experiments.py --experiment all --epochs 200
"""

import os
import subprocess
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pathlib import Path
import numpy as np


class PoolFormerExperiments:
    """Run systematic PoolFormer experiments with ablation study"""
    
    def __init__(self, base_dir='./experiments_poolformer', epochs=200, batch_size=128):
        self.base_dir = base_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        os.makedirs(base_dir, exist_ok=True)
        
        # Ablation configurations
        self.ablation_configs = {
            'baseline': {
                'pooling_type': 'avg',
                'activation': 'gelu',
                'description': 'Original PoolFormer'
            },
            'max_only': {
                'pooling_type': 'max',
                'activation': 'gelu',
                'description': 'Max pooling + GELU'
            },
            'hybrid_only': {
                'pooling_type': 'hybrid',
                'activation': 'gelu',
                'description': 'Hybrid pooling + GELU'
            },
            'silu_only': {
                'pooling_type': 'avg',
                'activation': 'silu',
                'description': 'Avg pooling + SiLU'
            },
            'max_silu': {
                'pooling_type': 'max',
                'activation': 'silu',
                'description': 'Max pooling + SiLU'
            },
            'hybrid_silu': {
                'pooling_type': 'hybrid',
                'activation': 'silu',
                'description': 'Hybrid pooling + SiLU (OURS)'
            }
        }
    
    def run_training(self, exp_name, dataset='cifar10', **kwargs):
        """Run single training experiment with logging"""
        
        exp_dir = os.path.join(self.base_dir, dataset, exp_name)
        os.makedirs(exp_dir, exist_ok=True)
        
        log_file = os.path.join(exp_dir, "train_log.txt")
        log_f = open(log_file, "a")
        
        # Build command
        cmd = [
            'python', 'poolformer_train.py',
            '--dataset', dataset,
            '--epochs', str(self.epochs),
            '--batch_size', str(self.batch_size),
            '--exp_name', exp_name,
            '--out_dir', exp_dir,
            '--save_every', str(max(10, self.epochs // 10))
        ]
        
        for key, value in kwargs.items():
            cmd.extend([f'--{key}', str(value)])
        
        print(f"\n{'='*70}")
        print(f"Running experiment: {exp_name}")
        print(f"Dataset: {dataset.upper()}")
        print(f"Config: {kwargs}")
        print(f"Command: {' '.join(cmd)}")
        print(f"{'='*70}\n")
        
        log_f.write("="*70 + "\n")
        log_f.write(f"TRAINING LOG FOR: {exp_name}\n")
        log_f.write(f"DATASET: {dataset}\n")
        log_f.write(f"CONFIG: {kwargs}\n")
        log_f.write(f"COMMAND: {' '.join(cmd)}\n")
        log_f.write("="*70 + "\n\n")
        log_f.flush()
        
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            
            for line in process.stdout:
                print(line, end="")
                log_f.write(line)
            
            process.wait()
            log_f.close()
            
            if process.returncode != 0:
                print(f"Error: training failed for {exp_name}")
                return False
            
            return True
        
        except Exception as e:
            print(f"Error running experiment {exp_name}: {e}")
            log_f.write(f"\nERROR: {e}\n")
            log_f.close()
            return False
    
    def run_evaluation(self, exp_name, dataset='cifar10'):
        """Run comprehensive evaluation"""
        
        exp_dir = os.path.join(self.base_dir, dataset, exp_name)
        
        if not os.path.exists(exp_dir):
            print(f"Experiment directory not found: {exp_dir}")
            return None
        
        output_csv = os.path.join(exp_dir, 'eval_results.csv')
        log_file = os.path.join(exp_dir, "eval_log.txt")
        log_f = open(log_file, "a")
        
        cmd = [
            'python', 'poolformer_eval.py',
            '--checkpoints_dir', exp_dir,
            '--dataset', dataset,
            '--output_csv', output_csv
        ]
        
        print(f"\nEvaluating experiment: {exp_name} on {dataset}")
        log_f.write("="*70 + "\n")
        log_f.write(f"EVALUATION LOG FOR: {exp_name}\n")
        log_f.write(f"DATASET: {dataset}\n")
        log_f.write(f"COMMAND: {' '.join(cmd)}\n")
        log_f.write("="*70 + "\n\n")
        log_f.flush()
        
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            
            for line in process.stdout:
                print(line, end="")
                log_f.write(line)
            
            process.wait()
            log_f.close()
            
            if process.returncode != 0:
                print("Evaluation failed.")
                return None
            
            if os.path.exists(output_csv):
                return pd.read_csv(output_csv)
        
        except Exception as e:
            print(f"Error evaluating {exp_name}: {e}")
            log_f.write(f"\nERROR: {e}\n")
            log_f.close()
        
        return None
    
    def experiment_ablation(self, dataset='cifar10'):
        """Run ablation study - isolate contribution of each component"""
        
        print("\n" + "="*70)
        print(f"ABLATION STUDY: {dataset.upper()}")
        print("="*70)
        print("Testing 6 configurations:")
        for name, config in self.ablation_configs.items():
            print(f"  {name:15s}: {config['description']}")
        print("="*70)
        
        results = {}
        
        for variant_name, config in self.ablation_configs.items():
            exp_name = f'ablation_{variant_name}_{self.timestamp}'
            
            print(f"\n>>> Training: {variant_name} - {config['description']}")
            
            success = self.run_training(
                exp_name,
                dataset=dataset,
                pooling_type=config['pooling_type'],
                activation=config['activation']
            )
            
            if success:
                df = self.run_evaluation(exp_name, dataset=dataset)
                if df is not None:
                    best_acc = df['test_acc'].max()
                    final_acc = df['test_acc'].iloc[-1]
                    results[variant_name] = {
                        'best_acc': best_acc,
                        'final_acc': final_acc,
                        'config': config
                    }
                    print(f"✓ {variant_name}: Best={best_acc:.2f}%, Final={final_acc:.2f}%")
        
        # Save results
        self._save_ablation_results(dataset, results)
        self._plot_ablation_results(dataset, results)
        
        return results
    
    def experiment_extended_training(self, dataset='cifar10'):
        """Compare baseline vs proposed with extended training"""
        
        print("\n" + "="*70)
        print(f"EXTENDED TRAINING COMPARISON: {dataset.upper()}")
        print("="*70)
        
        configs = {
            'baseline_extended': {
                'pooling_type': 'avg',
                'activation': 'gelu',
                'description': 'Baseline (200 epochs)'
            },
            'proposed_extended': {
                'pooling_type': 'hybrid',
                'activation': 'silu',
                'description': 'Ours (200 epochs)'
            }
        }
        
        results = {}
        
        for variant_name, config in configs.items():
            exp_name = f'extended_{variant_name}_{self.timestamp}'
            
            success = self.run_training(
                exp_name,
                dataset=dataset,
                pooling_type=config['pooling_type'],
                activation=config['activation']
            )
            
            if success:
                df = self.run_evaluation(exp_name, dataset=dataset)
                if df is not None:
                    results[variant_name] = df
        
        # Plot training curves
        self._plot_training_curves(dataset, results)
        
        return results
    
    def experiment_multi_dataset(self):
        """Run ablation on multiple datasets"""
        
        print("\n" + "="*70)
        print("MULTI-DATASET EVALUATION")
        print("="*70)
        
        datasets = ['cifar10', 'cifar100', 'tiny_imagenet']
        all_results = {}
        
        for dataset in datasets:
            print(f"\n>>> Running ablation on {dataset.upper()}")
            results = self.experiment_ablation(dataset=dataset)
            all_results[dataset] = results
        
        # Create comparison table
        self._create_comparison_table(all_results)
        
        return all_results
    
    def _save_ablation_results(self, dataset, results):
        """Save ablation results to JSON and CSV"""
        
        # JSON format
        results_file = os.path.join(
            self.base_dir,
            f'ablation_{dataset}_{self.timestamp}.json'
        )
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # CSV format for easy analysis
        csv_file = os.path.join(
            self.base_dir,
            f'ablation_{dataset}_{self.timestamp}.csv'
        )
        
        rows = []
        for variant, data in results.items():
            rows.append({
                'variant': variant,
                'pooling': data['config']['pooling_type'],
                'activation': data['config']['activation'],
                'best_acc': data['best_acc'],
                'final_acc': data['final_acc'],
                'description': data['config']['description']
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(csv_file, index=False)
        
        print(f"\nResults saved to:")
        print(f"  - {results_file}")
        print(f"  - {csv_file}")
    
    def _plot_ablation_results(self, dataset, results):
        """Create visualization of ablation results"""
        
        if not results:
            print("No results to plot")
            return
        
        # Prepare data
        variants = list(results.keys())
        best_accs = [results[v]['best_acc'] for v in variants]
        final_accs = [results[v]['final_acc'] for v in variants]
        
        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Best Accuracy
        ax1 = axes[0]
        colors = ['#ff7f0e' if v == 'baseline' else '#2ca02c' if v == 'hybrid_silu' else '#1f77b4' 
                  for v in variants]
        bars1 = ax1.bar(range(len(variants)), best_accs, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_xlabel('Configuration', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Best Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title(f'Ablation Study: Best Accuracy ({dataset.upper()})', 
                      fontsize=14, fontweight='bold')
        ax1.set_xticks(range(len(variants)))
        ax1.set_xticklabels(variants, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (v, bar) in enumerate(zip(best_accs, bars1)):
            ax1.text(i, v + 0.3, f'{v:.2f}%', ha='center', va='bottom', 
                    fontweight='bold', fontsize=10)
        
        # Plot 2: Improvement over baseline
        ax2 = axes[1]
        baseline_acc = results['baseline']['best_acc']
        improvements = [results[v]['best_acc'] - baseline_acc for v in variants]
        colors2 = ['#d62728' if imp < 0 else '#2ca02c' for imp in improvements]
        bars2 = ax2.bar(range(len(variants)), improvements, color=colors2, alpha=0.8, edgecolor='black')
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Configuration', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Improvement over Baseline (%)', fontsize=12, fontweight='bold')
        ax2.set_title(f'Ablation Study: Relative Improvement ({dataset.upper()})', 
                      fontsize=14, fontweight='bold')
        ax2.set_xticks(range(len(variants)))
        ax2.set_xticklabels(variants, rotation=45, ha='right')
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (imp, bar) in enumerate(zip(improvements, bars2)):
            y_pos = imp + 0.1 if imp > 0 else imp - 0.1
            ax2.text(i, y_pos, f'{imp:+.2f}%', ha='center', 
                    va='bottom' if imp > 0 else 'top',
                    fontweight='bold', fontsize=10)
        
        plt.tight_layout()
        
        plot_file = os.path.join(
            self.base_dir,
            f'ablation_{dataset}_{self.timestamp}.png'
        )
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {plot_file}")
        plt.close()
    
    def _plot_training_curves(self, dataset, results):
        """Plot training curves comparison"""
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        for variant_name, df in results.items():
            label = 'Baseline' if 'baseline' in variant_name else 'Ours'
            color = '#ff7f0e' if 'baseline' in variant_name else '#2ca02c'
            linestyle = '--' if 'baseline' in variant_name else '-'
            
            # Plot training accuracy
            axes[0].plot(df['epoch'], df['train_acc'], 
                        label=f'{label} (Train)', 
                        color=color, linestyle=linestyle, linewidth=2, alpha=0.7)
            
            # Plot test accuracy
            axes[1].plot(df['epoch'], df['test_acc'], 
                        label=f'{label} (Test)', 
                        color=color, linestyle=linestyle, linewidth=2.5)
        
        axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Training Accuracy (%)', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Training Curves ({dataset.upper()})', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(alpha=0.3)
        
        axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold')
        axes[1].set_title(f'Test Curves ({dataset.upper()})', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        plot_file = os.path.join(
            self.base_dir,
            f'training_curves_{dataset}_{self.timestamp}.png'
        )
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: {plot_file}")
        plt.close()
    
    def _create_comparison_table(self, all_results):
        """Create comparison table across datasets"""
        
        print("\n" + "="*70)
        print("MULTI-DATASET COMPARISON TABLE")
        print("="*70)
        
        # Prepare data
        rows = []
        for dataset, results in all_results.items():
            for variant, data in results.items():
                rows.append({
                    'Dataset': dataset.upper(),
                    'Variant': variant,
                    'Pooling': data['config']['pooling_type'],
                    'Activation': data['config']['activation'],
                    'Best Acc (%)': f"{data['best_acc']:.2f}",
                    'Final Acc (%)': f"{data['final_acc']:.2f}"
                })
        
        df = pd.DataFrame(rows)
        
        # Save to CSV
        csv_file = os.path.join(
            self.base_dir,
            f'multi_dataset_comparison_{self.timestamp}.csv'
        )
        df.to_csv(csv_file, index=False)
        
        # Print table
        print(df.to_string(index=False))
        print(f"\nTable saved to: {csv_file}")
        
        # Create pivot table for paper
        pivot = df.pivot_table(
            index='Variant',
            columns='Dataset',
            values='Best Acc (%)',
            aggfunc='first'
        )
        
        pivot_file = os.path.join(
            self.base_dir,
            f'paper_table_{self.timestamp}.csv'
        )
        pivot.to_csv(pivot_file)
        
        print("\n" + "="*70)
        print("PIVOT TABLE (for paper):")
        print("="*70)
        print(pivot.to_string())
        print(f"\nPivot table saved to: {pivot_file}")


def parse_args():
    p = argparse.ArgumentParser(description='Run PoolFormer experiments')
    
    p.add_argument('--experiment', type=str, required=True,
                   choices=['ablation', 'extended', 'multi_dataset', 'all'],
                   help='Which experiment to run')
    p.add_argument('--dataset', type=str, default='cifar10',
                   choices=['cifar10', 'cifar100', 'tiny_imagenet'],
                   help='Dataset for single experiment')
    p.add_argument('--epochs', type=int, default=200,
                   help='Number of training epochs')
    p.add_argument('--batch_size', type=int, default=128,
                   help='Batch size for training')
    p.add_argument('--base_dir', type=str, default='./experiments_poolformer',
                   help='Base directory for experiments')
    
    return p.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("POOLFORMER COMPREHENSIVE EXPERIMENTS")
    print("="*70)
    print(f"Experiment type: {args.experiment}")
    print(f"Dataset: {args.dataset}")
    print(f"Epochs per run: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output directory: {args.base_dir}")
    print("="*70)
    
    runner = PoolFormerExperiments(
        base_dir=args.base_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    all_results = {}
    
    if args.experiment == 'ablation':
        results = runner.experiment_ablation(dataset=args.dataset)
        all_results['ablation'] = results
    
    elif args.experiment == 'extended':
        results = runner.experiment_extended_training(dataset=args.dataset)
        all_results['extended'] = results
    
    elif args.experiment == 'multi_dataset':
        results = runner.experiment_multi_dataset()
        all_results['multi_dataset'] = results
    
    elif args.experiment == 'all':
        # Run ablation on each dataset
        for dataset in ['cifar10', 'cifar100', 'tiny_imagenet']:
            results = runner.experiment_ablation(dataset=dataset)
            all_results[f'ablation_{dataset}'] = results
        
        # Create overall comparison
        runner._create_comparison_table({
            'cifar10': all_results['ablation_cifar10'],
            'cifar100': all_results['ablation_cifar100'],
            'tiny_imagenet': all_results['ablation_tiny_imagenet']
        })
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED!")
    print("="*70)
    print(f"Results saved in: {args.base_dir}")
    print("="*70)


if __name__ == '__main__':
    main()