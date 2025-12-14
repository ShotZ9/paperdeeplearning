#!/usr/bin/env python3
"""
analyze_results.py
Analyze and visualize BYOL experiment results

Usage:
    python analyze_results.py --csv linear_eval_results.csv
    python analyze_results.py --experiments_dir ./experiments
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path


def plot_training_curve(csv_path, save_path=None):
    """Plot accuracy vs epoch curve"""
    
    df = pd.read_csv(csv_path)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(df['epoch'], df['best_accuracy'], 
            marker='o', linewidth=2, markersize=6,
            label='Best Accuracy', color='steelblue')
    ax.plot(df['epoch'], df['final_accuracy'], 
            marker='s', linewidth=2, markersize=6, 
            label='Final Accuracy', color='coral', alpha=0.7)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('BYOL Linear Evaluation Progress', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Annotate best point
    best_idx = df['best_accuracy'].idxmax()
    best_epoch = df.loc[best_idx, 'epoch']
    best_acc = df.loc[best_idx, 'best_accuracy']
    
    ax.annotate(f'Best: {best_acc:.2f}%\n@epoch {best_epoch}',
                xy=(best_epoch, best_acc),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_experiments(experiments_dir):
    """Compare multiple experiments"""
    
    experiments_dir = Path(experiments_dir)
    
    if not experiments_dir.exists():
        print(f"Directory not found: {experiments_dir}")
        return
    
    # Collect all CSV results
    results = []
    
    for exp_dir in experiments_dir.iterdir():
        if not exp_dir.is_dir():
            continue
        
        csv_path = exp_dir / 'linear_eval_results.csv'
        config_path = exp_dir / 'config.json'
        
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            best_acc = df['best_accuracy'].max()
            
            # Load config if available
            config = {}
            if config_path.exists():
                with open(config_path, 'r') as f:
                    config = json.load(f)
            
            results.append({
                'experiment': exp_dir.name,
                'best_accuracy': best_acc,
                'backbone': config.get('backbone', 'unknown'),
                'aug_strength': config.get('aug_strength', 'unknown'),
                'tau': config.get('tau', 'unknown'),
                'epochs': config.get('epochs', 'unknown')
            })
    
    if not results:
        print("No results found in experiments directory")
        return
    
    # Create DataFrame
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('best_accuracy', ascending=False)
    
    # Print summary
    print("\n" + "="*80)
    print("EXPERIMENT COMPARISON SUMMARY")
    print("="*80)
    print(df_results.to_string(index=False))
    print("="*80)
    
    # Save to CSV
    summary_path = experiments_dir / 'experiments_summary.csv'
    df_results.to_csv(summary_path, index=False)
    print(f"\nSummary saved to: {summary_path}")
    
    # Visualizations
    visualize_comparison(df_results, experiments_dir)


def visualize_comparison(df, output_dir):
    """Create comparison visualizations"""
    
    # 1. Overall accuracy comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.viridis(range(len(df)))
    bars = ax.bar(range(len(df)), df['best_accuracy'], color=colors, alpha=0.8)
    
    ax.set_xlabel('Experiment', fontsize=12)
    ax.set_ylabel('Best Accuracy (%)', fontsize=12)
    ax.set_title('BYOL Experiments Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df['experiment'], rotation=45, ha='right', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, df['best_accuracy'])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plot_path = output_dir / 'experiments_comparison.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {plot_path}")
    plt.close()
    
    # 2. Grouped by backbone (if multiple)
    if len(df['backbone'].unique()) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        backbone_groups = df.groupby('backbone')['best_accuracy'].mean().sort_values(ascending=False)
        
        bars = ax.bar(range(len(backbone_groups)), backbone_groups.values, 
                     color='skyblue', alpha=0.8)
        ax.set_xlabel('Backbone', fontsize=12)
        ax.set_ylabel('Average Best Accuracy (%)', fontsize=12)
        ax.set_title('Accuracy by Backbone Architecture', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(backbone_groups)))
        ax.set_xticklabels(backbone_groups.index, fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, backbone_groups.values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}%',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plot_path = output_dir / 'backbone_comparison.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Backbone comparison saved to: {plot_path}")
        plt.close()
    
    # 3. Grouped by augmentation (if multiple)
    if len(df['aug_strength'].unique()) > 1 and 'unknown' not in df['aug_strength'].values:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        aug_groups = df.groupby('aug_strength')['best_accuracy'].mean()
        aug_order = ['light', 'medium', 'strong']
        aug_groups = aug_groups.reindex([x for x in aug_order if x in aug_groups.index])
        
        bars = ax.bar(range(len(aug_groups)), aug_groups.values,
                     color='coral', alpha=0.8)
        ax.set_xlabel('Augmentation Strength', fontsize=12)
        ax.set_ylabel('Average Best Accuracy (%)', fontsize=12)
        ax.set_title('Accuracy by Augmentation Strength', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(aug_groups)))
        ax.set_xticklabels(aug_groups.index, fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, aug_groups.values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}%',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        plot_path = output_dir / 'augmentation_comparison.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Augmentation comparison saved to: {plot_path}")
        plt.close()


def analyze_single_experiment(csv_path):
    """Detailed analysis of single experiment"""
    
    df = pd.read_csv(csv_path)
    
    print("\n" + "="*60)
    print("SINGLE EXPERIMENT ANALYSIS")
    print("="*60)
    print(f"Total checkpoints: {len(df)}")
    print(f"Best accuracy: {df['best_accuracy'].max():.2f}%")
    print(f"Best epoch: {df.loc[df['best_accuracy'].idxmax(), 'epoch']}")
    print(f"Final accuracy: {df['final_accuracy'].iloc[-1]:.2f}%")
    print(f"Accuracy improvement: {df['best_accuracy'].max() - df['best_accuracy'].min():.2f}%")
    print("="*60)
    
    # Statistics
    print("\nAccuracy Statistics:")
    print(df[['best_accuracy', 'final_accuracy']].describe())
    
    # Plot
    output_path = csv_path.replace('.csv', '_plot.png')
    plot_training_curve(csv_path, save_path=output_path)


def generate_report(experiments_dir):
    """Generate comprehensive HTML report"""
    
    experiments_dir = Path(experiments_dir)
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>BYOL Experiments Report</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            h1 { color: #2c3e50; }
            h2 { color: #34495e; margin-top: 30px; }
            table { border-collapse: collapse; width: 100%; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
            th { background-color: #3498db; color: white; }
            tr:nth-child(even) { background-color: #f2f2f2; }
            img { max-width: 100%; margin: 20px 0; }
            .best { background-color: #d4edda !important; font-weight: bold; }
        </style>
    </head>
    <body>
        <h1>BYOL Experiments Report</h1>
        <p>Generated: {timestamp}</p>
    """
    
    from datetime import datetime
    html_content = html_content.format(timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    # Add summary table
    summary_csv = experiments_dir / 'experiments_summary.csv'
    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        
        html_content += "<h2>Experiments Summary</h2>"
        html_content += df.to_html(index=False, classes='summary-table')
    
    # Add plots
    html_content += "<h2>Visualizations</h2>"
    
    for img_path in experiments_dir.glob('*.png'):
        html_content += f'<h3>{img_path.stem.replace("_", " ").title()}</h3>'
        html_content += f'<img src="{img_path.name}" alt="{img_path.stem}">'
    
    html_content += """
    </body>
    </html>
    """
    
    # Save HTML report
    report_path = experiments_dir / 'experiments_report.html'
    with open(report_path, 'w') as f:
        f.write(html_content)
    
    print(f"\nHTML report generated: {report_path}")


def parse_args():
    p = argparse.ArgumentParser(description='Analyze BYOL experiment results')
    
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--csv', type=str, help='Single CSV file to analyze')
    group.add_argument('--experiments_dir', type=str, 
                      help='Directory containing multiple experiments')
    
    p.add_argument('--generate_report', action='store_true',
                   help='Generate HTML report')
    
    return p.parse_args()


def main():
    args = parse_args()
    
    if args.csv:
        # Analyze single experiment
        if not os.path.exists(args.csv):
            print(f"Error: File not found: {args.csv}")
            return
        
        analyze_single_experiment(args.csv)
    
    elif args.experiments_dir:
        # Compare multiple experiments
        compare_experiments(args.experiments_dir)
        
        if args.generate_report:
            generate_report(args.experiments_dir)


if __name__ == '__main__':
    main()