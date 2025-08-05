#!/usr/bin/env python3

"""
Comprehensive Correlation Analysis: WM Quality Metrics vs SAILOR Performance
Shows all network sizes (256, 384, 768) on the same plot with interpolation
Updated with new checkpoints: 256_r4, 768_r3 (no 384_r4)
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import seaborn as sns
from pathlib import Path

# Set style for better plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 12

def load_quality_metrics():
    """Load quality metrics from all checkpoints"""
    
    # Network configurations with SAILOR performance values (updated by user)
    networks = {
        '256': {
            'checkpoints': ['r0', 'r1', 'r2', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9', 'r10'],
            'sailor_performance': [0.26, 0.26, 0.32, 0.24, 0.26, 0.3, 0.4, 0.4, 0.46, 0.4],  # Updated values from user
            'color': '#1f77b4',  # Blue
            'marker': 'o'
        },
        '384': {
            'checkpoints': ['r0', 'r1', 'r2', 'r4', 'r5', 'r6', 'r8', 'r9'], 
            'sailor_performance': [0.26, 0.28, 0.32, 0.42, 0.48, 0.5, 0.6, 0.6],  # Updated values 
            'color': '#ff7f0e',  # Orange
            'marker': 's'
        },
        '512': {
            'checkpoints': ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9'],
            'sailor_performance': [0.3, 0.3, 0.4, 0.4, 0.58, 0.5, 0.56, 0.62, 0.58, 0.5], 
            'color': '#2ca02c',  # Green
            'marker': '^'
        },
        '768': {
            'checkpoints': ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9'],
            'sailor_performance': [0.34, 0.34, 0.42, 0.44, 0.54, 0.56, 0.54, 0.58, 0.62, 0.62], 
            'color': '#d62728',  # Red
            'marker': 's'
        },
        '1024': {
            'checkpoints': ['r0', 'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9'],
            'sailor_performance': [0.34, 0.38, 0.46, 0.46, 0.46, 0.54, 0.54, 0.6, 0.6, 0.6], 
            'color': '#9467bd',  # Purple
            'marker': 'D'
        }
    }
    
    all_data = {}
    
    for network_size, config in networks.items():
        print(f"Loading {network_size} network data...")
        
        network_data = {
            'sailor_performance': config['sailor_performance'],
            'mse': [], 'psnr': [], 'ssim': [], 'lpips': [],
            'color': config['color'],
            'marker': config['marker']
        }
        
        for checkpoint in config['checkpoints']:
            # Try both with and without trailing comma
            file_path = f"../results/{network_size}/{checkpoint}/quality_metrics.json"
            if not os.path.exists(file_path):
                file_path = f"../results/{network_size}/{checkpoint},/quality_metrics.json"
            
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    summary = data['summary']
                    
                    # Extract mean values for each metric
                    network_data['mse'].append(summary['mse']['mean'])
                    network_data['psnr'].append(summary['psnr']['mean'])
                    network_data['ssim'].append(summary['ssim']['mean'])
                    network_data['lpips'].append(summary['lpips']['mean'])
                    
                    print(f"  {checkpoint}: MSE={summary['mse']['mean']:.1f}, "
                          f"PSNR={summary['psnr']['mean']:.1f}, "
                          f"SSIM={summary['ssim']['mean']:.3f}, "
                          f"LPIPS={summary['lpips']['mean']:.3f}")
                    
            except FileNotFoundError:
                print(f"  Warning: {file_path} not found, skipping...")
                # Remove corresponding SAILOR performance value if file not found
                idx = config['checkpoints'].index(checkpoint)
                if idx < len(network_data['sailor_performance']):
                    network_data['sailor_performance'].pop(idx)
                continue
                
        all_data[network_size] = network_data
        
    return all_data

def create_interpolation(x_data, y_data, x_range):
    """Create interpolation for smooth curves"""
    if len(x_data) < 2:
        return x_data, y_data
    
    # Only interpolate if we have enough points and they span a range
    if max(x_data) > min(x_data):
        try:
            f = interp1d(x_data, y_data, kind='linear', fill_value='extrapolate')
            x_smooth = np.linspace(min(x_data), max(x_data), 50)
            y_smooth = f(x_smooth)
            return x_smooth, y_smooth
        except:
            return x_data, y_data
    else:
        return x_data, y_data

def plot_comprehensive_correlation():
    """Create comprehensive correlation plots"""
    
    # Load all data
    all_data = load_quality_metrics()
    
    # Create 2x2 subplot layout
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = [
        ('mse', 'MSE (Lower = Better)', 'MSE'),
        ('psnr', 'PSNR (Higher = Better)', 'PSNR (dB)'),  
        ('ssim', 'SSIM (Higher = Better)', 'SSIM'),
        ('lpips', 'LPIPS (Lower = Better)', 'LPIPS')
    ]
    
    # Colors and network size mapping
    network_labels = {
        '256': 'd=256',
        '384': 'd=384', 
        '512': 'd=512',
        '768': 'd=768',
        '1024': 'd=1024'
    }
    
    for idx, (metric_key, title, ylabel) in enumerate(metrics):
        ax = axes[idx]
        
        # Plot each network size
        for network_size, data in all_data.items():
            if len(data[metric_key]) == 0:
                continue
                
            sailor_perf = np.array(data['sailor_performance'])
            metric_vals = np.array(data[metric_key])
            
            # Plot actual data points
            ax.scatter(sailor_perf, metric_vals, 
                      color=data['color'], 
                      marker=data['marker'],
                      s=100, 
                      alpha=0.8,
                      label=network_labels[network_size],
                      zorder=5)
            
            # Add interpolation line
            x_smooth, y_smooth = create_interpolation(sailor_perf, metric_vals, 
                                                    [min(sailor_perf), max(sailor_perf)])
            if len(x_smooth) > 1:
                ax.plot(x_smooth, y_smooth, 
                       color=data['color'], 
                       linestyle='-', 
                       alpha=0.6, 
                       linewidth=2,
                       zorder=3)
        
        # Customize subplot
        ax.set_xlabel('SAILOR Performance (MPPI Success Rate)', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        
        # Set reasonable axis limits
        all_sailor_vals = []
        all_metric_vals = []
        for data in all_data.values():
            if len(data[metric_key]) > 0:
                all_sailor_vals.extend(data['sailor_performance'])
                all_metric_vals.extend(data[metric_key])
        
        if all_sailor_vals and all_metric_vals:
            sailor_range = max(all_sailor_vals) - min(all_sailor_vals)
            metric_range = max(all_metric_vals) - min(all_metric_vals)
            
            ax.set_xlim(min(all_sailor_vals) - 0.05 * sailor_range, 
                       max(all_sailor_vals) + 0.05 * sailor_range)
            ax.set_ylim(min(all_metric_vals) - 0.05 * metric_range,
                       max(all_metric_vals) + 0.05 * metric_range)
    
    plt.tight_layout()
    
    # Save the plot
    output_file = "comprehensive_correlation_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n📊 Comprehensive correlation plot saved: {output_file}")
    
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*80)
    print("📋 COMPREHENSIVE CORRELATION SUMMARY")
    print("="*80)
    
    for network_size, data in all_data.items():
        if len(data['mse']) == 0:
            continue
            
        print(f"\n🔧 {network_labels[network_size]}:")
        print(f"   SAILOR Performance Range: {min(data['sailor_performance']):.3f} - {max(data['sailor_performance']):.3f}")
        print(f"   MSE Range: {min(data['mse']):.1f} - {max(data['mse']):.1f}")
        print(f"   PSNR Range: {min(data['psnr']):.1f} - {max(data['psnr']):.1f} dB")
        print(f"   SSIM Range: {min(data['ssim']):.3f} - {max(data['ssim']):.3f}")
        print(f"   LPIPS Range: {min(data['lpips']):.3f} - {max(data['lpips']):.3f}")
    
    print(f"\n🎯 Key Insights:")
    print(f"   • Total checkpoints evaluated: {sum(len(d['mse']) for d in all_data.values())}")
    print(f"   • Network sizes compared: {len(all_data)}")
    print(f"   • Metrics analyzed: {len(metrics)}")
    
    return all_data

if __name__ == "__main__":
    print("🚀 Starting Comprehensive Correlation Analysis...")
    print("📊 Analyzing WM Quality Metrics vs SAILOR Performance")
    print(f"🔍 Network sizes: 256, 384, 768 dimensions\n")
    
    data = plot_comprehensive_correlation()
    
    print(f"\n✅ Analysis complete!")
    print(f"📈 Check the generated plot for correlation insights!") 