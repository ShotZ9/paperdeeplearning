#!/usr/bin/env python3
"""
run_experiments.py
Automated experiments for BYOL hyperparameter tuning and sensitivity analysis

Usage:
    # Test different augmentation strengths
    python run_experiments.py --experiment augmentation --epochs 30
    
    # Test different EMA decay rates (tau)
    python run_experiments.py --experiment tau --epochs 30
    
    # Test different projector/predictor architectures
    python run_experiments.py --experiment architecture --epochs 30
    
    # Test different backbones
    python run_experiments.py --experiment backbone --epochs 50
    
    # Run all experiments
    python run_experiments.py --experiment all --epochs 30
"""

import os
import subprocess
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime


class BYOLExperiments:
    """Run systematic BYOL experiments"""
    
    def __init__(self, base_dir='./experiments', epochs=30, batch_size=256):
        self.base_dir = base_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        os.makedirs(base_dir, exist_ok=True)
    
    def run_training(self, exp_name, **kwargs):
        """Run single training experiment with logging"""

        exp_dir = os.path.join(self.base_dir, exp_name)
        os.makedirs(exp_dir, exist_ok=True)

        # Logging file
        log_file = os.path.join(exp_dir, "train_log.txt")
        log_f = open(log_file, "a")

        # Build command
        cmd = [
            'python', 'byol_train.py',
            '--epochs', str(self.epochs),
            '--batch_size', str(self.batch_size),
            '--exp_name', exp_name,
            '--out_dir', exp_dir,
            '--save_every', str(max(5, self.epochs // 5))
        ]

        for key, value in kwargs.items():
            cmd.extend([f'--{key}', str(value)])

        print(f"\n{'='*60}")
        print(f"Running experiment: {exp_name}")
        print(f"Command: {' '.join(cmd)}")
        print(f"{'='*60}\n")

        # Write header to log
        log_f.write("="*60 + "\n")
        log_f.write(f"TRAINING LOG FOR: {exp_name}\n")
        log_f.write(f"COMMAND: {' '.join(cmd)}\n")
        log_f.write("="*60 + "\n\n")
        log_f.flush()

        try:
            # Redirect training output to log file AND console
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )

            for line in process.stdout:
                print(line, end="")       # tetap muncul di console
                log_f.write(line)         # simpan ke log
            process.wait()

            log_f.close()

            if process.returncode != 0:
                print(f"Error: training failed")
                return False

            return True

        except Exception as e:
            print(f"Error running experiment {exp_name}: {e}")
            log_f.write(f"\nERROR: {e}\n")
            log_f.close()
            return False

    def run_evaluation(self, exp_name, backbone='resnet18'):
        """Run linear evaluation with logging"""
        
        exp_dir = os.path.join(self.base_dir, exp_name)
        
        if not os.path.exists(exp_dir):
            print(f"Experiment directory not found: {exp_dir}")
            return None
    
        output_csv = os.path.join(exp_dir, 'linear_eval_results.csv')
        log_file = os.path.join(exp_dir, "eval_log.txt")
        log_f = open(log_file, "a")
    
        cmd = [
            'python', 'linear_eval.py',
            '--checkpoints_dir', exp_dir,
            '--backbone', backbone,
            '--epochs', '20',
            '--output_csv', output_csv
        ]
    
        print(f"\nEvaluating experiment: {exp_name}")
        log_f.write("="*60 + "\n")
        log_f.write(f"EVALUATION LOG FOR: {exp_name}\n")
        log_f.write(f"COMMAND: {' '.join(cmd)}\n")
        log_f.write("="*60 + "\n\n")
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
    
    def experiment_augmentation(self):
        """Test different augmentation strengths"""
        
        print("\n" + "="*60)
        print("EXPERIMENT 1: Augmentation Sensitivity Analysis")
        print("="*60)
        
        aug_strengths = ['light', 'medium', 'strong']
        results = {}
        
        for aug in aug_strengths:
            exp_name = f'aug_{aug}_{self.timestamp}'
            
            success = self.run_training(
                exp_name,
                aug_strength=aug,
                backbone='resnet18',
                tau=0.996
            )
            
            if success:
                df = self.run_evaluation(exp_name, backbone='resnet18')
                if df is not None:
                    best_acc = df['best_accuracy'].max()
                    results[aug] = best_acc
        
        # Save and visualize results
        self._save_results('augmentation', results)
        self._plot_results('augmentation', results, 
                          'Augmentation Strength', 
                          'Best Accuracy (%)')
        
        return results
    
    def experiment_tau(self):
        """Test different EMA decay rates"""
        
        print("\n" + "="*60)
        print("EXPERIMENT 2: EMA Decay Rate (τ) Analysis")
        print("="*60)
        
        tau_values = [0.99, 0.996, 0.999]
        results = {}
        
        for tau in tau_values:
            exp_name = f'tau_{tau}_{self.timestamp}'
            
            success = self.run_training(
                exp_name,
                tau=tau,
                backbone='resnet18',
                aug_strength='medium'
            )
            
            if success:
                df = self.run_evaluation(exp_name, backbone='resnet18')
                if df is not None:
                    best_acc = df['best_accuracy'].max()
                    results[tau] = best_acc
        
        self._save_results('tau', results)
        self._plot_results('tau', results, 
                          'EMA Decay Rate (τ)', 
                          'Best Accuracy (%)')
        
        return results
    
    def experiment_architecture(self):
        """Test different projector/predictor architectures"""
        
        print("\n" + "="*60)
        print("EXPERIMENT 3: Projector/Predictor Architecture Analysis")
        print("="*60)
        
        configs = [
            {'projector_layers': 1, 'predictor_layers': 1, 'name': 'shallow_1-1'},
            {'projector_layers': 2, 'predictor_layers': 2, 'name': 'medium_2-2'},
            {'projector_layers': 3, 'predictor_layers': 2, 'name': 'deep_3-2'},
        ]
        
        results = {}
        
        for config in configs:
            exp_name = f'arch_{config["name"]}_{self.timestamp}'
            
            success = self.run_training(
                exp_name,
                projector_layers=config['projector_layers'],
                predictor_layers=config['predictor_layers'],
                backbone='resnet18',
                aug_strength='medium',
                tau=0.996
            )
            
            if success:
                df = self.run_evaluation(exp_name, backbone='resnet18')
                if df is not None:
                    best_acc = df['best_accuracy'].max()
                    results[config['name']] = best_acc
        
        self._save_results('architecture', results)
        self._plot_results('architecture', results,
                          'Architecture Config',
                          'Best Accuracy (%)')
        
        return results
    
    def experiment_backbone(self):
        """Test different backbone architectures"""
        
        print("\n" + "="*60)
        print("EXPERIMENT 4: Backbone Architecture Comparison")
        print("="*60)
        
        backbones = ['resnet18','resnet50', 'mobilenet_v2']
        results = {}
        
        for backbone in backbones:
            exp_name = f'backbone_{backbone}_{self.timestamp}'
            
            success = self.run_training(
                exp_name,
                backbone=backbone,
                aug_strength='medium',
                tau=0.996
            )
            
            if success:
                df = self.run_evaluation(exp_name, backbone=backbone)
                if df is not None:
                    best_acc = df['best_accuracy'].max()
                    results[backbone] = best_acc
        
        self._save_results('backbone', results)
        self._plot_results('backbone', results,
                          'Backbone Architecture',
                          'Best Accuracy (%)')
        
        return results
    
    def _save_results(self, experiment_name, results):
        """Save experiment results to JSON"""
        
        results_file = os.path.join(
            self.base_dir, 
            f'{experiment_name}_results_{self.timestamp}.json'
        )
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
    
    def _plot_results(self, experiment_name, results, xlabel, ylabel):
        """Create visualization of results"""
        
        if not results:
            print("No results to plot")
            return
        
        plt.figure(figsize=(10, 6))
        
        keys = list(results.keys())
        values = list(results.values())
        
        plt.bar(range(len(keys)), values, color='steelblue', alpha=0.8)
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.title(f'BYOL Experiment: {experiment_name.title()}', fontsize=14, fontweight='bold')
        plt.xticks(range(len(keys)), keys, rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        # Add value labels on bars
        for i, v in enumerate(values):
            plt.text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom', fontweight='bold')
        
        plot_file = os.path.join(
            self.base_dir,
            f'{experiment_name}_plot_{self.timestamp}.png'
        )
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {plot_file}")
        
        plt.close()


def parse_args():
    p = argparse.ArgumentParser(description='Run BYOL experiments')
    
    p.add_argument('--experiment', type=str, required=True,
                   choices=['augmentation', 'tau', 'architecture', 'backbone', 'all'],
                   help='Which experiment to run')
    p.add_argument('--epochs', type=int, default=30,
                   help='Number of training epochs per experiment')
    p.add_argument('--batch_size', type=int, default=256,
                   help='Batch size for training')
    p.add_argument('--base_dir', type=str, default='./experiments',
                   help='Base directory for experiments')
    
    return p.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*60)
    print("BYOL HYPERPARAMETER EXPERIMENTS")
    print("="*60)
    print(f"Experiment type: {args.experiment}")
    print(f"Epochs per run: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output directory: {args.base_dir}")
    print("="*60)
    
    # Initialize experiment runner
    runner = BYOLExperiments(
        base_dir=args.base_dir,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Run experiments
    all_results = {}
    
    if args.experiment == 'augmentation' or args.experiment == 'all':
        results = runner.experiment_augmentation()
        all_results['augmentation'] = results
    
    if args.experiment == 'tau' or args.experiment == 'all':
        results = runner.experiment_tau()
        all_results['tau'] = results
    
    if args.experiment == 'architecture' or args.experiment == 'all':
        results = runner.experiment_architecture()
        all_results['architecture'] = results
    
    if args.experiment == 'backbone' or args.experiment == 'all':
        results = runner.experiment_backbone()
        all_results['backbone'] = results
    
    # Summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    
    for exp_name, results in all_results.items():
        print(f"\n{exp_name.upper()}:")
        for key, value in results.items():
            print(f"  {key}: {value:.2f}%")
        
        if results:
            best_key = max(results, key=results.get)
            print(f"  → Best: {best_key} ({results[best_key]:.2f}%)")
    
    print("\n" + "="*60)
    print("All experiments completed!")
    print("="*60)


if __name__ == '__main__':
    main()