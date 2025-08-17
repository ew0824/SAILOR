#!/usr/bin/env python3
"""
Success Rate vs Speed Tradeoff Plot

This script creates a focused visualization showing the success rate vs speed tradeoff
for the SAILOR intermittent MPPI results.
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

def create_success_speed_tradeoff_plot(data, output_dir):
    """Create success rate vs speed tradeoff plot"""
    results = data['results']
    
    # Extract data
    resolutions = [r['resolution'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    wall_times = [r['wall_time'] for r in results]
    eval_calls = [r['eval_calls'] for r in results]
    speedups = [r['speedup'] for r in results]
    
    # Create figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # Plot 1: Success Rate vs Wall Time (Speed)
    ax1.scatter(wall_times, success_rates, 
               c=[COLORS.get(r, '#gray') for r in resolutions],
               s=300, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add resolution labels with arrows
    for i, (res, sr, wt) in enumerate(zip(resolutions, success_rates, wall_times)):
        ax1.annotate(res.upper(), 
                    (wt, sr),
                    xytext=(10, 10), textcoords='offset points',
                    fontweight='bold', fontsize=14,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    # Add Pareto frontier line
    sorted_data = sorted(zip(wall_times, success_rates))
    sorted_wt, sorted_sr = zip(*sorted_data)
    ax1.plot(sorted_wt, sorted_sr, 'k--', alpha=0.7, linewidth=3, label='Pareto Frontier')
    
    ax1.set_xlabel('Wall Time (seconds)', fontweight='bold', fontsize=14)
    ax1.set_ylabel('Success Rate', fontweight='bold', fontsize=14)
    ax1.set_title('Success Rate vs Execution Speed\n(SAILOR Intermittent MPPI)', 
                 fontweight='bold', fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=12)
    
    # Add insights box
    high_res = next((r for r in results if r['resolution'] == 'high'), None)
    low_res = next((r for r in results if r['resolution'] == 'low'), None)
    
    if high_res and low_res:
        time_reduction = (high_res['wall_time'] - low_res['wall_time']) / high_res['wall_time']
        success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
        
        insight_text = f"Key Insights:\n• Time reduction: {time_reduction:.1%}\n• Success rate difference: {success_diff:.1%}\n• Speedup: {low_res['speedup']:.2f}x"
        
        ax1.text(0.02, 0.98, insight_text, transform=ax1.transAxes, 
               fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    # Plot 2: Success Rate vs Eval Calls (Computational Cost)
    ax2.scatter(eval_calls, success_rates, 
               c=[COLORS.get(r, '#gray') for r in resolutions],
               s=300, alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add resolution labels with arrows
    for i, (res, sr, ec) in enumerate(zip(resolutions, success_rates, eval_calls)):
        ax2.annotate(res.upper(), 
                    (ec, sr),
                    xytext=(10, 10), textcoords='offset points',
                    fontweight='bold', fontsize=14,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    # Add efficiency frontier line
    sorted_data = sorted(zip(eval_calls, success_rates))
    sorted_ec, sorted_sr = zip(*sorted_data)
    ax2.plot(sorted_ec, sorted_sr, 'k--', alpha=0.7, linewidth=3, label='Efficiency Frontier')
    
    ax2.set_xlabel('Total Eval Calls', fontweight='bold', fontsize=14)
    ax2.set_ylabel('Success Rate', fontweight='bold', fontsize=14)
    ax2.set_title('Success Rate vs Computational Cost\n(SAILOR Intermittent MPPI)', 
                 fontweight='bold', fontsize=16)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=12)
    
    # Add insights box
    if high_res and low_res:
        eval_reduction = (high_res['eval_calls'] - low_res['eval_calls']) / high_res['eval_calls']
        efficiency_gain = low_res['efficiency'] / high_res['efficiency']
        
        insight_text = f"Key Insights:\n• Eval calls reduction: {eval_reduction:.1%}\n• Efficiency gain: {efficiency_gain:.1f}x\n• Performance maintained: {success_diff:.1%} diff"
        
        ax2.text(0.02, 0.98, insight_text, transform=ax2.transAxes, 
               fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"success_speed_tradeoff_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Success rate vs speed tradeoff plot saved to: {plot_path}")
    
    return plot_path

def create_combined_tradeoff_plot(data, output_dir):
    """Create a comprehensive tradeoff plot showing all metrics"""
    results = data['results']
    
    # Extract data
    resolutions = [r['resolution'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    wall_times = [r['wall_time'] for r in results]
    eval_calls = [r['eval_calls'] for r in results]
    speedups = [r['speedup'] for r in results]
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # Create scatter plot with size representing eval_calls and color representing speedup
    scatter = ax.scatter(wall_times, success_rates, 
                        c=speedups, s=[ec*20 for ec in eval_calls], 
                        cmap='viridis', alpha=0.8, edgecolor='black', linewidth=2)
    
    # Add resolution labels
    for i, (res, sr, wt) in enumerate(zip(resolutions, success_rates, wall_times)):
        ax.annotate(res.upper(), 
                   (wt, sr),
                   xytext=(10, 10), textcoords='offset points',
                   fontweight='bold', fontsize=14,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    # Add Pareto frontier
    sorted_data = sorted(zip(wall_times, success_rates))
    sorted_wt, sorted_sr = zip(*sorted_data)
    ax.plot(sorted_wt, sorted_sr, 'k--', alpha=0.7, linewidth=3, label='Pareto Frontier')
    
    # Customize plot
    ax.set_xlabel('Wall Time (seconds)', fontweight='bold', fontsize=14)
    ax.set_ylabel('Success Rate', fontweight='bold', fontsize=14)
    ax.set_title('SAILOR Intermittent MPPI: Success Rate vs Speed Tradeoff\n' + 
                'Color = Speedup, Size = Eval Calls', fontweight='bold', fontsize=16)
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Speedup Factor', fontweight='bold', fontsize=12)
    
    # Add comprehensive insights
    high_res = next((r for r in results if r['resolution'] == 'high'), None)
    low_res = next((r for r in results if r['resolution'] == 'low'), None)
    
    if high_res and low_res:
        time_reduction = (high_res['wall_time'] - low_res['wall_time']) / high_res['wall_time']
        eval_reduction = (high_res['eval_calls'] - low_res['eval_calls']) / high_res['eval_calls']
        success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
        efficiency_gain = low_res['efficiency'] / high_res['efficiency']
        
        insight_text = f"Tradeoff Analysis:\n" + \
                      f"• Time reduction: {time_reduction:.1%}\n" + \
                      f"• Eval calls reduction: {eval_reduction:.1%}\n" + \
                      f"• Success rate difference: {success_diff:.1%}\n" + \
                      f"• Efficiency gain: {efficiency_gain:.1f}x\n" + \
                      f"• Speedup: {low_res['speedup']:.2f}x"
        
        ax.text(0.02, 0.98, insight_text, transform=ax.transAxes, 
               fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))
    
    plt.tight_layout()
    
    # Save plot
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"comprehensive_tradeoff_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comprehensive tradeoff plot saved to: {plot_path}")
    
    return plot_path

def print_tradeoff_analysis(data):
    """Print detailed tradeoff analysis"""
    results = data['results']
    
    print("\n" + "="*80)
    print("SUCCESS RATE VS SPEED TRADEOFF ANALYSIS")
    print("="*80)
    
    # Sort by wall time for tradeoff analysis
    sorted_results = sorted(results, key=lambda x: x['wall_time'])
    
    print(f"\n📊 TRADEOFF CURVE ANALYSIS:")
    print("-" * 50)
    
    for i, result in enumerate(sorted_results):
        if i == 0:
            print(f"• {result['resolution'].upper()}: {result['success_rate']:.1%} success, {result['wall_time']:.1f}s (baseline)")
        else:
            prev = sorted_results[i-1]
            time_diff = prev['wall_time'] - result['wall_time']
            success_diff = result['success_rate'] - prev['success_rate']
            time_ratio = result['wall_time'] / prev['wall_time']
            
            print(f"• {result['resolution'].upper()}: {result['success_rate']:.1%} success, {result['wall_time']:.1f}s")
            print(f"  → {time_diff:.1f}s faster, {success_diff:+.1%} success rate change")
            print(f"  → {time_ratio:.2f}x speedup, {result['speedup']:.2f}x vs baseline")
    
    # Pareto optimal analysis
    print(f"\n🎯 PARETO OPTIMAL ANALYSIS:")
    print("-" * 40)
    
    # Find Pareto optimal points (no other point dominates in both dimensions)
    pareto_optimal = []
    for i, result in enumerate(results):
        dominated = False
        for j, other in enumerate(results):
            if i != j:
                # Check if 'other' dominates 'result' (better or equal in both dimensions)
                if (other['wall_time'] <= result['wall_time'] and 
                    other['success_rate'] >= result['success_rate'] and
                    (other['wall_time'] < result['wall_time'] or 
                     other['success_rate'] > result['success_rate'])):
                    dominated = True
                    break
        if not dominated:
            pareto_optimal.append(result)
    
    print(f"Pareto optimal resolutions: {[r['resolution'].upper() for r in pareto_optimal]}")
    
    # Best tradeoff point
    if pareto_optimal:
        best_tradeoff = min(pareto_optimal, key=lambda x: x['wall_time'] / x['success_rate'])
        print(f"Best efficiency point: {best_tradeoff['resolution'].upper()}")
        print(f"  → Success rate: {best_tradeoff['success_rate']:.1%}")
        print(f"  → Wall time: {best_tradeoff['wall_time']:.1f}s")
        print(f"  → Efficiency: {best_tradeoff['efficiency']:.4f}")
    
    print("\n" + "="*80)

def main():
    # Load results
    json_file = "temporal_scaling/sailor_comparison_complete_results.json"
    data = load_results(json_file)
    
    # Create output directory
    output_dir = Path("temporal_scaling/tradeoff_plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Creating Success Rate vs Speed Tradeoff Plots")
    print(f"📁 Output directory: {output_dir}")
    
    # Create plots
    tradeoff_plot = create_success_speed_tradeoff_plot(data, output_dir)
    comprehensive_plot = create_combined_tradeoff_plot(data, output_dir)
    
    # Print analysis
    print_tradeoff_analysis(data)
    
    print(f"\n🎉 Tradeoff analysis complete! Plots saved to: {output_dir}")

if __name__ == "__main__":
    main()

