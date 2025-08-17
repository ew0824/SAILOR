#!/usr/bin/env python3
"""
SAILOR Resolution Comparison Testing Script (Simple Version)

This script runs all resolution levels using the SAILOR evaluation structure
and generates comprehensive comparison showing eval calls, execution speed,
and success rates.

Usage:
    python run_sailor_comparison_simple.py --task robomimic__can --num_episodes 50 --model_path models/512
"""

import argparse
import time
import subprocess
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from termcolor import cprint
import os
import sys

# Add the parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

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
    
    # Sort metrics by resolution order
    resolution_order = ['high', 'med-high', 'med', 'med-low', 'low']
    metrics_sorted = []
    for res in resolution_order:
        for metric in metrics:
            if metric['resolution'] == res:
                metrics_sorted.append(metric)
                break
    
    resolutions = [m['resolution'] for m in metrics_sorted]
    success_rates = [m['success_rate'] for m in metrics_sorted]
    eval_calls = [m['eval_calls'] for m in metrics_sorted]
    wall_times = [m['wall_time'] for m in metrics_sorted]
    speedups = [m['speedup'] for m in metrics_sorted]
    eval_reductions = [m['eval_reduction'] for m in metrics_sorted]
    efficiencies = [m['efficiency'] for m in metrics_sorted]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('SAILOR Intermittent MPPI Resolution Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Success Rate vs Resolution
    ax1 = axes[0, 0]
    colors1 = [COLORS.get(r, '#gray') for r in resolutions]
    bars1 = ax1.bar(resolutions, success_rates, color=colors1)
    ax1.set_title('Success Rate by Resolution', fontweight='bold')
    ax1.set_ylabel('Success Rate')
    ax1.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars1, success_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Eval Calls vs Resolution
    ax2 = axes[0, 1]
    colors2 = [COLORS.get(r, '#gray') for r in resolutions]
    bars2 = ax2.bar(resolutions, eval_calls, color=colors2)
    ax2.set_title('Evaluation Calls by Resolution', fontweight='bold')
    ax2.set_ylabel('Total Eval Calls')
    
    # Add value labels on bars
    for bar, value in zip(bars2, eval_calls):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(eval_calls)*0.01,
                f'{int(value)}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Wall Time vs Resolution
    ax3 = axes[0, 2]
    colors3 = [COLORS.get(r, '#gray') for r in resolutions]
    bars3 = ax3.bar(resolutions, wall_times, color=colors3)
    ax3.set_title('Execution Time by Resolution', fontweight='bold')
    ax3.set_ylabel('Wall Time (seconds)')
    
    # Add value labels on bars
    for bar, value in zip(bars3, wall_times):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(wall_times)*0.01,
                f'{value:.1f}s', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Speedup vs Resolution
    ax4 = axes[1, 0]
    colors4 = [COLORS.get(r, '#gray') for r in resolutions]
    bars4 = ax4.bar(resolutions, speedups, color=colors4)
    ax4.set_title('Speedup vs High Resolution', fontweight='bold')
    ax4.set_ylabel('Speedup Factor')
    ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Baseline')
    
    # Add value labels on bars
    for bar, value in zip(bars4, speedups):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(speedups)*0.01,
                f'{value:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Plot 5: Eval Calls Reduction vs Resolution
    ax5 = axes[1, 1]
    colors5 = [COLORS.get(r, '#gray') for r in resolutions]
    bars5 = ax5.bar(resolutions, eval_reductions, color=colors5)
    ax5.set_title('Eval Calls Reduction vs High Resolution', fontweight='bold')
    ax5.set_ylabel('Reduction Factor')
    ax5.set_ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars5, eval_reductions):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 6: Efficiency (Success Rate / Eval Calls)
    ax6 = axes[1, 2]
    colors6 = [COLORS.get(r, '#gray') for r in resolutions]
    bars6 = ax6.bar(resolutions, efficiencies, color=colors6)
    ax6.set_title('Efficiency (Success Rate / Eval Calls)', fontweight='bold')
    ax6.set_ylabel('Efficiency')
    
    # Add value labels on bars
    for bar, value in zip(bars6, efficiencies):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(efficiencies)*0.01,
                f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plots
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"sailor_resolution_comparison_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    cprint(f"📊 Plots saved to: {plot_path}", "green")
    
    return plot_path

def save_summary_csv(metrics, output_dir):
    """Save summary statistics to CSV"""
    if not metrics:
        return None
        
    # Create CSV manually without pandas
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"sailor_resolution_summary_{timestamp}.csv"
    
    with open(csv_path, 'w') as f:
        # Write header
        header = ['resolution', 'success_rate', 'eval_calls', 'wall_time', 'speedup', 'eval_reduction', 'efficiency', 'episode_length', 'avg_reward']
        f.write(','.join(header) + '\n')
        
        # Write data
        for metric in metrics:
            row = [
                metric['resolution'],
                f"{metric['success_rate']:.4f}",
                str(metric['eval_calls']),
                f"{metric['wall_time']:.2f}",
                f"{metric['speedup']:.4f}",
                f"{metric['eval_reduction']:.4f}",
                f"{metric['efficiency']:.6f}",
                f"{metric['episode_length']:.2f}",
                f"{metric['avg_reward']:.2f}"
            ]
            f.write(','.join(row) + '\n')
    
    cprint(f"📄 Summary CSV saved to: {csv_path}", "green")
    return csv_path

def print_summary_table(metrics):
    """Print a nicely formatted summary table"""
    if not metrics:
        return
        
    cprint("\n" + "="*90, "cyan")
    cprint("SAILOR INTERMITTENT MPPI RESOLUTION COMPARISON SUMMARY", "cyan", attrs=["bold"])
    cprint("="*90, "cyan")
    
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
    
    cprint("="*90, "cyan")
    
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
    plot_path = create_comparison_plots(metrics, output_dir)
    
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

