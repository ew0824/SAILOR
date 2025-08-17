#!/usr/bin/env python3
"""
Results Plotting Script for Intermittent Rollout Experiments

This script creates comprehensive visualizations of the results from intermittent rollout experiments,
showing the tradeoffs between success rate, computational efficiency, and speed across different resolutions.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import argparse
from datetime import datetime

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_results(json_path):
    """Load results from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def extract_metrics(data):
    """Extract key metrics from the results data"""
    resolutions = []
    success_rates = []
    avg_rewards = []
    steps_per_sec = []
    efficiencies = []
    eval_calls_per_step = []
    
    for resolution, results in data['results'].items():
        summary = results['summary']
        resolutions.append(resolution)
        success_rates.append(summary['success_rate'] * 100)  # Convert to percentage
        avg_rewards.append(summary['avg_reward'])
        steps_per_sec.append(summary['steps_per_sec'])
        efficiencies.append(summary['efficiency'])
        
        # Calculate eval calls per step
        eval_calls_per_step.append(summary['total_eval_calls'] / summary['total_steps'])
    
    return {
        'resolutions': resolutions,
        'success_rates': success_rates,
        'avg_rewards': avg_rewards,
        'steps_per_sec': steps_per_sec,
        'efficiencies': efficiencies,
        'eval_calls_per_step': eval_calls_per_step
    }

def create_comparison_plots(data, output_dir=None):
    """Create comprehensive comparison plots"""
    metrics = extract_metrics(data)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Intermittent Rollout Resolution Comparison\nSAILOR MPPI - Robomimic Can Task', 
                 fontsize=16, fontweight='bold')
    
    resolutions = metrics['resolutions']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(resolutions)]
    
    # 1. Success Rate vs Resolution
    ax1 = axes[0, 0]
    bars1 = ax1.bar(resolutions, metrics['success_rates'], color=colors, alpha=0.8, edgecolor='black')
    ax1.set_title('Success Rate by Resolution', fontweight='bold')
    ax1.set_xlabel('Resolution Level')
    ax1.set_ylabel('Success Rate (%)')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, metrics['success_rates']):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # 2. Average Reward vs Resolution
    ax2 = axes[0, 1]
    bars2 = ax2.bar(resolutions, metrics['avg_rewards'], color=colors, alpha=0.8, edgecolor='black')
    ax2.set_title('Average Reward by Resolution', fontweight='bold')
    ax2.set_xlabel('Resolution Level')
    ax2.set_ylabel('Average Reward')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, metrics['avg_rewards']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Steps per Second (Speed) vs Resolution
    ax3 = axes[0, 2]
    bars3 = ax3.bar(resolutions, metrics['steps_per_sec'], color=colors, alpha=0.8, edgecolor='black')
    ax3.set_title('Execution Speed by Resolution', fontweight='bold')
    ax3.set_xlabel('Resolution Level')
    ax3.set_ylabel('Steps per Second')
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars3, metrics['steps_per_sec']):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Efficiency vs Resolution
    ax4 = axes[1, 0]
    bars4 = ax4.bar(resolutions, metrics['efficiencies'], color=colors, alpha=0.8, edgecolor='black')
    ax4.set_title('Planning Efficiency by Resolution', fontweight='bold')
    ax4.set_xlabel('Resolution Level')
    ax4.set_ylabel('Efficiency (Planning Steps / Eval Calls)')
    ax4.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars4, metrics['efficiencies']):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # 5. Eval Calls per Step vs Resolution
    ax5 = axes[1, 1]
    bars5 = ax5.bar(resolutions, metrics['eval_calls_per_step'], color=colors, alpha=0.8, edgecolor='black')
    ax5.set_title('Evaluation Intensity by Resolution', fontweight='bold')
    ax5.set_xlabel('Resolution Level')
    ax5.set_ylabel('Eval Calls per Step')
    ax5.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars5, metrics['eval_calls_per_step']):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height + 0.2,
                f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
    
    # 6. Success Rate vs Speed Tradeoff
    ax6 = axes[1, 2]
    scatter = ax6.scatter(metrics['steps_per_sec'], metrics['success_rates'], 
                         c=colors, s=200, alpha=0.8, edgecolors='black', linewidth=2)
    ax6.set_title('Success Rate vs Speed Tradeoff', fontweight='bold')
    ax6.set_xlabel('Steps per Second')
    ax6.set_ylabel('Success Rate (%)')
    ax6.grid(True, alpha=0.3)
    
    # Add labels for each point
    for i, res in enumerate(resolutions):
        ax6.annotate(res, (metrics['steps_per_sec'][i], metrics['success_rates'][i]),
                    xytext=(5, 5), textcoords='offset points', fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    if output_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = Path(output_dir) / f"resolution_comparison_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to: {plot_path}")
    
    return fig

def create_detailed_episode_plot(data, output_dir=None):
    """Create detailed episode-by-episode analysis"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Episode-by-Episode Analysis\nSAILOR MPPI - Robomimic Can Task', 
                 fontsize=16, fontweight='bold')
    
    resolutions = list(data['results'].keys())
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(resolutions)]
    
    # 1. Success/Failure distribution
    ax1 = axes[0, 0]
    success_counts = []
    failure_counts = []
    
    for resolution in resolutions:
        episodes = data['results'][resolution]['episodes']
        successes = sum(1 for ep in episodes if ep['success'])
        failures = len(episodes) - successes
        success_counts.append(successes)
        failure_counts.append(failures)
    
    x = np.arange(len(resolutions))
    width = 0.6
    
    bars1 = ax1.bar(x, success_counts, width, label='Success', color='green', alpha=0.7)
    bars2 = ax1.bar(x, failure_counts, width, bottom=success_counts, label='Failure', color='red', alpha=0.7)
    
    ax1.set_title('Success/Failure Distribution', fontweight='bold')
    ax1.set_xlabel('Resolution Level')
    ax1.set_ylabel('Number of Episodes')
    ax1.set_xticks(x)
    ax1.set_xticklabels(resolutions)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Add count labels
    for i, (succ, fail) in enumerate(zip(success_counts, failure_counts)):
        if succ > 0:
            ax1.text(i, succ/2, str(succ), ha='center', va='center', fontweight='bold', color='white')
        if fail > 0:
            ax1.text(i, succ + fail/2, str(fail), ha='center', va='center', fontweight='bold', color='white')
    
    # 2. Reward distribution by resolution
    ax2 = axes[0, 1]
    reward_data = []
    labels = []
    
    for resolution in resolutions:
        episodes = data['results'][resolution]['episodes']
        rewards = [ep['reward'] for ep in episodes]
        reward_data.append(rewards)
        labels.append(resolution)
    
    box_plot = ax2.boxplot(reward_data, labels=labels, patch_artist=True)
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_title('Reward Distribution by Resolution', fontweight='bold')
    ax2.set_xlabel('Resolution Level')
    ax2.set_ylabel('Episode Reward')
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. Steps distribution by resolution  
    ax3 = axes[1, 0]
    steps_data = []
    
    for resolution in resolutions:
        episodes = data['results'][resolution]['episodes']
        steps = [ep['steps'] for ep in episodes]
        steps_data.append(steps)
    
    box_plot2 = ax3.boxplot(steps_data, labels=labels, patch_artist=True)
    for patch, color in zip(box_plot2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_title('Episode Length Distribution', fontweight='bold')
    ax3.set_xlabel('Resolution Level')
    ax3.set_ylabel('Steps per Episode')
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Eval calls vs steps correlation
    ax4 = axes[1, 1]
    
    for i, resolution in enumerate(resolutions):
        episodes = data['results'][resolution]['episodes']
        steps = [ep['steps'] for ep in episodes]
        eval_calls = [ep['eval_calls'] for ep in episodes]
        ax4.scatter(steps, eval_calls, label=resolution, color=colors[i], alpha=0.7, s=50)
    
    ax4.set_title('Eval Calls vs Episode Length', fontweight='bold')
    ax4.set_xlabel('Steps per Episode')
    ax4.set_ylabel('Eval Calls per Episode')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    if output_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = Path(output_dir) / f"episode_analysis_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved episode analysis plot to: {plot_path}")
    
    return fig

def create_summary_table(data, output_dir=None):
    """Create and save a summary table"""
    metrics = extract_metrics(data)
    
    # Create summary table
    summary_data = {
        'Resolution': metrics['resolutions'],
        'Success Rate (%)': [f"{sr:.1f}" for sr in metrics['success_rates']],
        'Avg Reward': [f"{ar:.1f}" for ar in metrics['avg_rewards']],
        'Steps/Sec': [f"{sps:.1f}" for sps in metrics['steps_per_sec']],
        'Efficiency': [f"{eff:.3f}" for eff in metrics['efficiencies']],
        'Eval Calls/Step': [f"{ec:.1f}" for ec in metrics['eval_calls_per_step']]
    }
    
    # Print summary table
    print("\n" + "="*80)
    print("INTERMITTENT ROLLOUT RESULTS SUMMARY")
    print("="*80)
    print(f"{'Resolution':<12} {'Success (%)':<12} {'Avg Reward':<12} {'Steps/Sec':<12} {'Efficiency':<12} {'Eval/Step':<12}")
    print("-"*80)
    
    for i in range(len(metrics['resolutions'])):
        print(f"{summary_data['Resolution'][i]:<12} "
              f"{summary_data['Success Rate (%)'][i]:<12} "
              f"{summary_data['Avg Reward'][i]:<12} "
              f"{summary_data['Steps/Sec'][i]:<12} "
              f"{summary_data['Efficiency'][i]:<12} "
              f"{summary_data['Eval Calls/Step'][i]:<12}")
    
    print("="*80)
    
    # Save as CSV if output directory provided
    if output_dir:
        import pandas as pd
        df = pd.DataFrame(summary_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = Path(output_dir) / f"resolution_summary_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved summary table to: {csv_path}")
    
    return summary_data

def print_key_insights(data):
    """Print key insights from the analysis"""
    print("\n" + "="*60)
    print("KEY INSIGHTS")
    print("="*60)
    
    if 'comparison_summary' in data and 'key_insights' in data['comparison_summary']:
        insights = data['comparison_summary']['key_insights']
        for key, insight in insights.items():
            print(f"• {key.replace('_', ' ').title()}: {insight}")
    
    # Calculate additional insights from the data
    metrics = extract_metrics(data)
    
    # Speed improvement
    max_speed = max(metrics['steps_per_sec'])
    min_speed = min(metrics['steps_per_sec'])
    speed_improvement = ((max_speed - min_speed) / min_speed) * 100
    
    # Efficiency ratio
    max_eff = max(metrics['efficiencies'])
    min_eff = min(metrics['efficiencies'])
    eff_ratio = max_eff / min_eff if min_eff > 0 else 0
    
    # Success rate range
    max_success = max(metrics['success_rates'])
    min_success = min(metrics['success_rates'])
    
    print(f"• Speed Improvement: {speed_improvement:.1f}% from lowest to highest resolution")
    print(f"• Efficiency Ratio: {eff_ratio:.1f}x improvement from high to low resolution")
    print(f"• Success Rate Range: {min_success:.1f}% - {max_success:.1f}%")
    print(f"• Evaluation Intensity: {min(metrics['eval_calls_per_step']):.1f} - {max(metrics['eval_calls_per_step']):.1f} calls per step")
    
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description="Plot intermittent rollout results")
    parser.add_argument('--input', type=str, default='temporal_scaling/results/run1.json',
                       help='Path to results JSON file')
    parser.add_argument('--output_dir', type=str, default='temporal_scaling/results',
                       help='Directory to save plots and summaries')
    parser.add_argument('--show', action='store_true', help='Show plots interactively')
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading results from: {args.input}")
    data = load_results(args.input)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate plots and analysis
    print("Creating comparison plots...")
    fig1 = create_comparison_plots(data, output_dir)
    
    print("Creating episode analysis plots...")
    fig2 = create_detailed_episode_plot(data, output_dir)
    
    print("Creating summary table...")
    summary = create_summary_table(data, output_dir)
    
    print("Analyzing key insights...")
    print_key_insights(data)
    
    if args.show:
        plt.show()
    
    print(f"\n✅ Analysis complete! Results saved to: {output_dir}")

if __name__ == "__main__":
    main()


