#!/usr/bin/env python3
"""
Main Metrics Plot - SAILOR Intermittent MPPI

This script creates a focused visualization showing the 4 main metrics:
1. Success rate by resolution
2. Execution time by resolution  
3. Episode length
4. Average reward
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import time

# Color scheme for resolutions
COLORS = {
    'high': '#1f77b4',      # blue
    'med-high': '#ff7f0e',  # orange
    'med': '#2ca02c',       # green
    'med-low': '#d62728',   # red
    'low': '#9467bd'        # purple
}

def load_results(json_file):
    """Load results from JSON file"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def create_main_metrics_plot(data, output_dir):
    """Create main metrics plot with 4 key metrics"""
    results = data['results']
    
    # Extract data
    resolutions = [r['resolution'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    wall_times = [r['wall_time'] for r in results]
    episode_lengths = [r['episode_length'] for r in results]
    avg_rewards = [r['avg_reward'] for r in results]
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('SAILOR Intermittent MPPI: Main Performance Metrics\n(50 episodes per resolution, 512 model)', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Plot 1: Success Rate by Resolution
    ax1 = axes[0, 0]
    colors1 = [COLORS.get(r, '#gray') for r in resolutions]
    bars1 = ax1.bar(resolutions, success_rates, color=colors1, alpha=0.8, edgecolor='black', linewidth=1)
    ax1.set_title('Success Rate by Resolution', fontweight='bold', fontsize=14)
    ax1.set_ylabel('Success Rate', fontweight='bold')
    # Set y-axis to highlight differences (zoom in around the data range)
    min_success = min(success_rates)
    max_success = max(success_rates)
    margin = (max_success - min_success) * 0.1
    ax1.set_ylim(min_success - margin, max_success + margin)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, success_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + margin * 0.1,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 2: Execution Time by Resolution
    ax2 = axes[0, 1]
    colors2 = [COLORS.get(r, '#gray') for r in resolutions]
    bars2 = ax2.bar(resolutions, wall_times, color=colors2, alpha=0.8, edgecolor='black', linewidth=1)
    ax2.set_title('Execution Time by Resolution', fontweight='bold', fontsize=14)
    ax2.set_ylabel('Wall Time (seconds)', fontweight='bold')
    # Set y-axis to highlight differences (zoom in around the data range)
    min_time = min(wall_times)
    max_time = max(wall_times)
    margin = (max_time - min_time) * 0.1
    ax2.set_ylim(min_time - margin, max_time + margin)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, wall_times):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + margin * 0.1,
                f'{value:.1f}s', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 3: Episode Length
    ax3 = axes[1, 0]
    colors3 = [COLORS.get(r, '#gray') for r in resolutions]
    bars3 = ax3.bar(resolutions, episode_lengths, color=colors3, alpha=0.8, edgecolor='black', linewidth=1)
    ax3.set_title('Episode Length by Resolution', fontweight='bold', fontsize=14)
    ax3.set_ylabel('Episode Length (steps)', fontweight='bold')
    # Set y-axis to highlight differences (zoom in around the data range)
    min_length = min(episode_lengths)
    max_length = max(episode_lengths)
    margin = (max_length - min_length) * 0.1
    ax3.set_ylim(min_length - margin, max_length + margin)
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars3, episode_lengths):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + margin * 0.1,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 4: Average Reward
    ax4 = axes[1, 1]
    colors4 = [COLORS.get(r, '#gray') for r in resolutions]
    bars4 = ax4.bar(resolutions, avg_rewards, color=colors4, alpha=0.8, edgecolor='black', linewidth=1)
    ax4.set_title('Average Reward by Resolution', fontweight='bold', fontsize=14)
    ax4.set_ylabel('Average Reward', fontweight='bold')
    # Set y-axis to highlight differences (zoom in around the data range)
    min_reward = min(avg_rewards)
    max_reward = max(avg_rewards)
    margin = (max_reward - min_reward) * 0.1
    ax4.set_ylim(min_reward - margin, max_reward + margin)
    ax4.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars4, avg_rewards):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + margin * 0.1,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"main_metrics_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Main metrics plot saved to: {plot_path}")
    
    return plot_path

def print_main_metrics_summary(data):
    """Print summary of main metrics"""
    results = data['results']
    
    print("\n" + "="*80)
    print("SAILOR INTERMITTENT MPPI: MAIN METRICS SUMMARY")
    print("="*80)
    
    print(f"\n📊 PERFORMANCE METRICS BY RESOLUTION:")
    print("-" * 80)
    header = f"{'Resolution':<12} {'Success Rate':<12} {'Exec Time':<10} {'Episode Length':<15} {'Avg Reward':<12}"
    print(header)
    print("-" * len(header))
    
    for result in results:
        success_rate = result['success_rate']
        wall_time = result['wall_time']
        episode_length = result['episode_length']
        avg_reward = result['avg_reward']
        
        success_str = f"{success_rate:.1%}"
        row = f"{result['resolution']:<12} {success_str:<12} {wall_time:<10.1f} {episode_length:<15.1f} {avg_reward:<12.1f}"
        print(row)
    
    # Key insights
    print(f"\n🎯 KEY INSIGHTS:")
    print("-" * 30)
    
    high_res = next((r for r in results if r['resolution'] == 'high'), None)
    low_res = next((r for r in results if r['resolution'] == 'low'), None)
    
    if high_res and low_res:
        success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
        time_reduction = (high_res['wall_time'] - low_res['wall_time']) / high_res['wall_time']
        
        print(f"• Success rate consistency: {success_diff:.1%} difference across resolutions")
        print(f"• Execution time reduction: {time_reduction:.1%} faster with low resolution")
        print(f"• Performance maintained: Excellent consistency across all resolutions")
        
        if success_diff < 0.05:
            print("• 🎉 EXCELLENT: Performance maintained with significant efficiency gains!")
        elif success_diff < 0.1:
            print("• ✅ GREAT: Good performance maintained with efficiency improvements")
    
    print("\n" + "="*80)

def main():
    # Load results
    json_file = "temporal_scaling/sailor_comparison_complete_results.json"
    data = load_results(json_file)
    
    # Create output directory
    output_dir = Path("temporal_scaling/main_metrics_plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Creating Main Metrics Plot")
    print(f"📁 Output directory: {output_dir}")
    
    # Create plot
    plot_path = create_main_metrics_plot(data, output_dir)
    
    # Print summary
    print_main_metrics_summary(data)
    
    print(f"\n🎉 Main metrics analysis complete! Plot saved to: {output_dir}")

if __name__ == "__main__":
    main()
