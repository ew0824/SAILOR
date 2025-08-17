#!/usr/bin/env python3
"""
SAILOR Resolution Comparison Testing Script

This script runs all resolution levels using the SAILOR evaluation structure
and generates comprehensive comparison plots showing eval calls, execution speed,
and success rates.

Usage:
    python run_sailor_comparison.py --task robomimic__can --num_episodes 50 --model_path models/512
"""

import argparse
import time
import subprocess
import json
import matplotlib.pyplot as plt
# import seaborn as sns  # Not available, use matplotlib only
import pandas as pd
import numpy as np
from pathlib import Path
from termcolor import cprint
import os
import sys

# Add the parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# Set up plotting style
plt.style.use('default')
# sns.set_palette("husl")  # Not available

# Resolution level definitions
RESOLUTION_LEVELS = {
    'high': 1,      # every state
    'med-high': 2,  # every 2 states
    'med': 4,       # every 4 states
    'med-low': 6,   # every 6 states
    'low': float('inf')  # just final state
}

# Color scheme for plots
COLORS = {
    'high': '#1f77b4',      # blue
    'med-high': '#ff7f0e',  # orange
    'med': '#2ca02c',       # green
    'med-low': '#d62728',   # red
    'low': '#9467bd'        # purple
}

def run_single_resolution(task, model_path, resolution, num_episodes, device="cuda:0"):
    """Run a single resolution experiment"""
    cprint(f"\n🔄 Running {resolution} resolution with {num_episodes} episodes...", "cyan")
    
    start_time = time.time()
    
    # Run the intermittent rollout SAILOR script
    cmd = [
        "python", "temporal_scaling/intermittent_rollout_sailor.py",
        "--task", task,
        "--model_path", model_path,
        "--resolution", resolution,
        "--eval_num_runs", str(num_episodes),
        "--device", device
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        end_time = time.time()
        
        if result.returncode != 0:
            cprint(f"❌ Error running {resolution}: {result.stderr}", "red")
            return None
            
        # Parse output to find the results file
        output_lines = result.stdout.split('\n')
        results_file = None
        
        for line in output_lines:
            if "Results saved to:" in line:
                results_file = line.split("Results saved to:")[-1].strip()
                break
        
        if not results_file:
            cprint(f"❌ Could not find results file for {resolution}", "red")
            return None
            
        # Load the results
        with open(results_file, 'r') as f:
            results = json.load(f)
            
        # Add timing information
        results['wall_time'] = end_time - start_time
        results['resolution'] = resolution
        
        cprint(f"✅ {resolution}: Success Rate: {results['success_rate']:.2%}, " +
               f"Eval Calls: {results.get('total_eval_calls', 'N/A')}, " +
               f"Time: {results['wall_time']:.1f}s", "green")
        
        return results
        
    except subprocess.TimeoutExpired:
        cprint(f"❌ Timeout running {resolution}", "red")
        return None
    except Exception as e:
        cprint(f"❌ Error running {resolution}: {e}", "red")
        return None

def calculate_metrics(results_list):
    """Calculate comparison metrics from results"""
    metrics = []
    
    # Find baseline (high resolution) for speedup calculations
    baseline_time = None
    baseline_eval_calls = None
    
    for result in results_list:
        if result and result['resolution'] == 'high':
            baseline_time = result['wall_time']
            baseline_eval_calls = result.get('total_eval_calls', 1)
            break
    
    for result in results_list:
        if result is None:
            continue
            
        resolution = result['resolution']
        
        # Calculate speedup
        speedup = baseline_time / result['wall_time'] if baseline_time else 1.0
        
        # Calculate eval calls reduction
        eval_calls = result.get('total_eval_calls', 0)
        eval_reduction = (baseline_eval_calls - eval_calls) / baseline_eval_calls if baseline_eval_calls else 0.0
        
        # Calculate efficiency (success rate / eval calls)
        efficiency = result['success_rate'] / max(eval_calls, 1) if eval_calls > 0 else 0
        
        metrics.append({
            'resolution': resolution,
            'success_rate': result['success_rate'],
            'eval_calls': eval_calls,
            'wall_time': result['wall_time'],
            'speedup': speedup,
            'eval_reduction': eval_reduction,
            'efficiency': efficiency,
            'episode_length': result.get('episode_length', 0),
            'avg_reward': result.get('avg_reward', 0)
        })
    
    return metrics

def create_comparison_plots(metrics, output_dir):
    """Create comprehensive comparison plots"""
    if not metrics:
        cprint("❌ No metrics to plot", "red")
        return
    
    df = pd.DataFrame(metrics)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('SAILOR Intermittent MPPI Resolution Comparison', fontsize=16, fontweight='bold')
    
    # Define resolution order for consistent plotting
    resolution_order = ['high', 'med-high', 'med', 'med-low', 'low']
    df['resolution'] = pd.Categorical(df['resolution'], categories=resolution_order, ordered=True)
    df = df.sort_values('resolution')
    
    # Plot 1: Success Rate vs Resolution
    ax1 = axes[0, 0]
    bars1 = ax1.bar(df['resolution'], df['success_rate'], 
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax1.set_title('Success Rate by Resolution', fontweight='bold')
    ax1.set_ylabel('Success Rate')
    ax1.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars1, df['success_rate']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Eval Calls vs Resolution
    ax2 = axes[0, 1]
    bars2 = ax2.bar(df['resolution'], df['eval_calls'],
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax2.set_title('Evaluation Calls by Resolution', fontweight='bold')
    ax2.set_ylabel('Total Eval Calls')
    
    # Add value labels on bars
    for bar, value in zip(bars2, df['eval_calls']):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['eval_calls'])*0.01,
                f'{int(value)}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Wall Time vs Resolution
    ax3 = axes[0, 2]
    bars3 = ax3.bar(df['resolution'], df['wall_time'],
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax3.set_title('Execution Time by Resolution', fontweight='bold')
    ax3.set_ylabel('Wall Time (seconds)')
    
    # Add value labels on bars
    for bar, value in zip(bars3, df['wall_time']):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['wall_time'])*0.01,
                f'{value:.1f}s', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Speedup vs Resolution
    ax4 = axes[1, 0]
    bars4 = ax4.bar(df['resolution'], df['speedup'],
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax4.set_title('Speedup vs High Resolution', fontweight='bold')
    ax4.set_ylabel('Speedup Factor')
    ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Baseline')
    
    # Add value labels on bars
    for bar, value in zip(bars4, df['speedup']):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['speedup'])*0.01,
                f'{value:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 5: Eval Calls Reduction vs Resolution
    ax5 = axes[1, 1]
    bars5 = ax5.bar(df['resolution'], df['eval_reduction'],
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax5.set_title('Eval Calls Reduction vs High Resolution', fontweight='bold')
    ax5.set_ylabel('Reduction Factor')
    ax5.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars5, df['eval_reduction']):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 6: Efficiency (Success Rate / Eval Calls)
    ax6 = axes[1, 2]
    bars6 = ax6.bar(df['resolution'], df['efficiency'],
                    color=[COLORS.get(r, '#gray') for r in df['resolution']])
    ax6.set_title('Efficiency (Success Rate / Eval Calls)', fontweight='bold')
    ax6.set_ylabel('Efficiency')
    
    # Add value labels on bars
    for bar, value in zip(bars6, df['efficiency']):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['efficiency'])*0.01,
                f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plots
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"sailor_resolution_comparison_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    cprint(f"📊 Plots saved to: {plot_path}", "green")
    
    # Also save individual focused plots
    
    # Success Rate vs Eval Calls scatter plot
    fig2, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    for _, row in df.iterrows():
        ax.scatter(row['eval_calls'], row['success_rate'], 
                  color=COLORS.get(row['resolution'], '#gray'),
                  s=200, alpha=0.7, label=row['resolution'])
        
        # Add resolution labels
        ax.annotate(row['resolution'], 
                   (row['eval_calls'], row['success_rate']),
                   xytext=(5, 5), textcoords='offset points',
                   fontweight='bold')
    
    ax.set_xlabel('Total Eval Calls', fontweight='bold')
    ax.set_ylabel('Success Rate', fontweight='bold')
    ax.set_title('Success Rate vs Computational Cost\n(SAILOR Intermittent MPPI)', 
                fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Add efficiency frontier line
    if len(df) > 1:
        # Sort by eval_calls for line plotting
        df_sorted = df.sort_values('eval_calls')
        ax.plot(df_sorted['eval_calls'], df_sorted['success_rate'], 
               'k--', alpha=0.5, linewidth=2, label='Efficiency Frontier')
    
    plt.tight_layout()
    efficiency_plot_path = output_dir / f"sailor_efficiency_plot_{timestamp}.png"
    plt.savefig(efficiency_plot_path, dpi=300, bbox_inches='tight')
    cprint(f"📊 Efficiency plot saved to: {efficiency_plot_path}", "green")
    
    return plot_path, efficiency_plot_path

def save_summary_csv(metrics, output_dir):
    """Save summary statistics to CSV"""
    if not metrics:
        return None
        
    df = pd.DataFrame(metrics)
    
    # Add some derived columns
    df['eval_calls_per_success'] = df['eval_calls'] / df['success_rate']
    df['time_per_success'] = df['wall_time'] / df['success_rate']
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"sailor_resolution_summary_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    
    cprint(f"📄 Summary CSV saved to: {csv_path}", "green")
    return csv_path

def print_summary_table(metrics):
    """Print a nicely formatted summary table"""
    if not metrics:
        return
        
    cprint("\n" + "="*80, "cyan")
    cprint("SAILOR INTERMITTENT MPPI RESOLUTION COMPARISON SUMMARY", "cyan", attrs=["bold"])
    cprint("="*80, "cyan")
    
    # Table header
    header = f"{'Resolution':<12} {'Success':<8} {'Eval Calls':<12} {'Time(s)':<8} {'Speedup':<8} {'Reduction':<10} {'Efficiency':<10}"
    cprint(header, "white", attrs=["bold"])
    cprint("-" * len(header), "white")
    
    # Sort by resolution order
    resolution_order = ['high', 'med-high', 'med', 'med-low', 'low']
    metrics_sorted = sorted(metrics, key=lambda x: resolution_order.index(x['resolution']) if x['resolution'] in resolution_order else 999)
    
    for metric in metrics_sorted:
        row = f"{metric['resolution']:<12} {metric['success_rate']:.1%:<8} {metric['eval_calls']:<12} {metric['wall_time']:<8.1f} {metric['speedup']:<8.2f} {metric['eval_reduction']:<10.1%} {metric['efficiency']:<10.4f}"
        cprint(row, "white")
    
    cprint("="*80, "cyan")
    
    # Key insights
    if len(metrics) > 1:
        high_res = next((m for m in metrics if m['resolution'] == 'high'), None)
        low_res = next((m for m in metrics if m['resolution'] == 'low'), None)
        
        if high_res and low_res:
            eval_reduction = (high_res['eval_calls'] - low_res['eval_calls']) / high_res['eval_calls']
            speedup = high_res['wall_time'] / low_res['wall_time']
            success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
            
            cprint("\nKEY INSIGHTS:", "yellow", attrs=["bold"])
            cprint(f"• Eval calls reduction (high → low): {eval_reduction:.1%}", "yellow")
            cprint(f"• Speedup (high → low): {speedup:.2f}x", "yellow")
            cprint(f"• Success rate difference: {success_diff:.1%}", "yellow")
            
            if success_diff < 0.1:  # Less than 10% difference
                cprint("• 🎉 Excellent performance maintained across resolutions!", "green", attrs=["bold"])
            elif success_diff < 0.2:  # Less than 20% difference
                cprint("• ✅ Good performance maintained with efficiency gains", "green")
            else:
                cprint("• ⚠️  Significant performance trade-off for efficiency", "yellow")

def main():
    parser = argparse.ArgumentParser(description="Run SAILOR resolution comparison")
    parser.add_argument("--task", type=str, default="robomimic__can", help="Task name")
    parser.add_argument("--model_path", type=str, default="models/512", help="Path to model directory")
    parser.add_argument("--num_episodes", type=int, default=50, help="Number of episodes per resolution")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--resolutions", type=str, nargs="+", 
                       default=["high", "med-high", "med", "low"],
                       choices=["high", "med-high", "med", "med-low", "low"],
                       help="Resolutions to test")
    parser.add_argument("--output_dir", type=str, default="temporal_scaling/sailor_results",
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cprint("🚀 Starting SAILOR Resolution Comparison", "cyan", attrs=["bold"])
    cprint(f"Task: {args.task}", "cyan")
    cprint(f"Model: {args.model_path}", "cyan")
    cprint(f"Episodes per resolution: {args.num_episodes}", "cyan")
    cprint(f"Resolutions: {args.resolutions}", "cyan")
    cprint(f"Output directory: {output_dir}", "cyan")
    
    # Run experiments
    results = []
    total_start_time = time.time()
    
    for resolution in args.resolutions:
        result = run_single_resolution(
            task=args.task,
            model_path=args.model_path,
            resolution=resolution,
            num_episodes=args.num_episodes,
            device=args.device
        )
        if result:
            results.append(result)
    
    total_time = time.time() - total_start_time
    
    if not results:
        cprint("❌ No successful results!", "red")
        return
    
    # Calculate metrics
    metrics = calculate_metrics(results)
    
    # Print summary
    print_summary_table(metrics)
    
    # Create plots
    plot_path, efficiency_path = create_comparison_plots(metrics, output_dir)
    
    # Save CSV summary
    csv_path = save_summary_csv(metrics, output_dir)
    
    # Save raw results
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    raw_results_path = output_dir / f"sailor_raw_results_{timestamp}.json"
    with open(raw_results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    cprint(f"\n🎉 Comparison completed in {total_time:.1f} seconds!", "green", attrs=["bold"])
    cprint(f"📊 Results saved to: {output_dir}", "green")

if __name__ == "__main__":
    main()
