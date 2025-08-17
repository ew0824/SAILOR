#!/usr/bin/env python3
"""
SAILOR Intermittent MPPI Comparison Plotting Script

This script creates comprehensive comparison plots for the SAILOR intermittent MPPI results,
showing success rates, eval calls, execution speed, and efficiency metrics.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path
import time

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Color scheme for plots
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

def create_comprehensive_plots(data, output_dir):
    """Create comprehensive comparison plots"""
    results = data['results']
    
    # Extract data
    resolutions = [r['resolution'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    eval_calls = [r['eval_calls'] for r in results]
    wall_times = [r['wall_time'] for r in results]
    speedups = [r['speedup'] for r in results]
    eval_reductions = [r['eval_reduction'] for r in results]
    efficiencies = [r['efficiency'] for r in results]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    fig.suptitle('SAILOR Intermittent MPPI Resolution Comparison\n(50 episodes per resolution, 512 model)', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Plot 1: Success Rate vs Resolution
    ax1 = axes[0, 0]
    colors1 = [COLORS.get(r, '#gray') for r in resolutions]
    bars1 = ax1.bar(resolutions, success_rates, color=colors1, alpha=0.8, edgecolor='black', linewidth=1)
    ax1.set_title('Success Rate by Resolution', fontweight='bold', fontsize=14)
    ax1.set_ylabel('Success Rate', fontweight='bold')
    ax1.set_ylim(0, 1.0)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, success_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 2: Eval Calls vs Resolution
    ax2 = axes[0, 1]
    colors2 = [COLORS.get(r, '#gray') for r in resolutions]
    bars2 = ax2.bar(resolutions, eval_calls, color=colors2, alpha=0.8, edgecolor='black', linewidth=1)
    ax2.set_title('Evaluation Calls by Resolution', fontweight='bold', fontsize=14)
    ax2.set_ylabel('Total Eval Calls', fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, eval_calls):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(eval_calls)*0.01,
                f'{int(value)}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 3: Wall Time vs Resolution
    ax3 = axes[0, 2]
    colors3 = [COLORS.get(r, '#gray') for r in resolutions]
    bars3 = ax3.bar(resolutions, wall_times, color=colors3, alpha=0.8, edgecolor='black', linewidth=1)
    ax3.set_title('Execution Time by Resolution', fontweight='bold', fontsize=14)
    ax3.set_ylabel('Wall Time (seconds)', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars3, wall_times):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(wall_times)*0.01,
                f'{value:.1f}s', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 4: Speedup vs Resolution
    ax4 = axes[1, 0]
    colors4 = [COLORS.get(r, '#gray') for r in resolutions]
    bars4 = ax4.bar(resolutions, speedups, color=colors4, alpha=0.8, edgecolor='black', linewidth=1)
    ax4.set_title('Speedup vs High Resolution', fontweight='bold', fontsize=14)
    ax4.set_ylabel('Speedup Factor', fontweight='bold')
    ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Baseline')
    ax4.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars4, speedups):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(speedups)*0.01,
                f'{value:.2f}x', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 5: Eval Calls Reduction vs Resolution
    ax5 = axes[1, 1]
    colors5 = [COLORS.get(r, '#gray') for r in resolutions]
    bars5 = ax5.bar(resolutions, eval_reductions, color=colors5, alpha=0.8, edgecolor='black', linewidth=1)
    ax5.set_title('Eval Calls Reduction vs High Resolution', fontweight='bold', fontsize=14)
    ax5.set_ylabel('Reduction Factor', fontweight='bold')
    ax5.set_ylim(0, 1.0)
    ax5.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars5, eval_reductions):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 6: Efficiency (Success Rate / Eval Calls)
    ax6 = axes[1, 2]
    colors6 = [COLORS.get(r, '#gray') for r in resolutions]
    bars6 = ax6.bar(resolutions, efficiencies, color=colors6, alpha=0.8, edgecolor='black', linewidth=1)
    ax6.set_title('Efficiency (Success Rate / Eval Calls)', fontweight='bold', fontsize=14)
    ax6.set_ylabel('Efficiency', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars6, efficiencies):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(efficiencies)*0.01,
                f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save comprehensive plot
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plot_path = output_dir / f"sailor_comprehensive_comparison_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comprehensive comparison plot saved to: {plot_path}")
    
    return plot_path

def create_efficiency_plot(data, output_dir):
    """Create focused efficiency plot showing success rate vs computational cost"""
    results = data['results']
    
    # Extract data
    resolutions = [r['resolution'] for r in results]
    success_rates = [r['success_rate'] for r in results]
    eval_calls = [r['eval_calls'] for r in results]
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # Plot scatter points
    for i, (res, sr, ec) in enumerate(zip(resolutions, success_rates, eval_calls)):
        ax.scatter(ec, sr, 
                  color=COLORS.get(res, '#gray'),
                  s=300, alpha=0.8, edgecolor='black', linewidth=2,
                  label=f'{res} (eval_calls={ec})')
        
        # Add resolution labels with arrows
        ax.annotate(res.upper(), 
                   (ec, sr),
                   xytext=(10, 10), textcoords='offset points',
                   fontweight='bold', fontsize=14,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.2'))
    
    # Add efficiency frontier line
    if len(results) > 1:
        # Sort by eval_calls for line plotting
        sorted_data = sorted(zip(eval_calls, success_rates))
        sorted_ec, sorted_sr = zip(*sorted_data)
        ax.plot(sorted_ec, sorted_sr, 
               'k--', alpha=0.7, linewidth=3, label='Efficiency Frontier')
    
    # Customize plot
    ax.set_xlabel('Total Eval Calls', fontweight='bold', fontsize=14)
    ax.set_ylabel('Success Rate', fontweight='bold', fontsize=14)
    ax.set_title('SAILOR Intermittent MPPI: Success Rate vs Computational Cost\n(50 episodes per resolution, 512 model)', 
                fontweight='bold', fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, loc='upper right')
    
    # Add performance insights
    high_res = next((r for r in results if r['resolution'] == 'high'), None)
    low_res = next((r for r in results if r['resolution'] == 'low'), None)
    
    if high_res and low_res:
        eval_reduction = (high_res['eval_calls'] - low_res['eval_calls']) / high_res['eval_calls']
        success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
        
        insight_text = f"Key Insights:\n• Eval calls reduction: {eval_reduction:.1%}\n• Success rate difference: {success_diff:.1%}\n• Efficiency gain: {low_res['efficiency']/high_res['efficiency']:.1f}x"
        
        ax.text(0.02, 0.98, insight_text, transform=ax.transAxes, 
               fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save efficiency plot
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    efficiency_plot_path = output_dir / f"sailor_efficiency_analysis_{timestamp}.png"
    plt.savefig(efficiency_plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Efficiency analysis plot saved to: {efficiency_plot_path}")
    
    return efficiency_plot_path

def create_summary_table(data, output_dir):
    """Create a summary table visualization"""
    results = data['results']
    
    # Create figure for table
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data
    table_data = []
    headers = ['Resolution', 'Success Rate', 'Eval Calls', 'Time (s)', 'Speedup', 'Reduction', 'Efficiency']
    
    for result in results:
        row = [
            result['resolution'].upper(),
            f"{result['success_rate']:.1%}",
            f"{result['eval_calls']}",
            f"{result['wall_time']:.1f}",
            f"{result['speedup']:.2f}x",
            f"{result['eval_reduction']:.1%}",
            f"{result['efficiency']:.4f}"
        ]
        table_data.append(row)
    
    # Create table
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center',
                    colWidths=[0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)
    
    # Color header row
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color data rows
    for i, result in enumerate(results, 1):
        for j in range(len(headers)):
            table[(i, j)].set_facecolor('#f0f0f0' if i % 2 == 0 else 'white')
    
    # Add title
    plt.title('SAILOR Intermittent MPPI Resolution Comparison Summary\n(50 episodes per resolution, 512 model)', 
             fontweight='bold', fontsize=16, pad=20)
    
    plt.tight_layout()
    
    # Save table
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    table_path = output_dir / f"sailor_summary_table_{timestamp}.png"
    plt.savefig(table_path, dpi=300, bbox_inches='tight')
    print(f"📊 Summary table saved to: {table_path}")
    
    return table_path

def print_analysis_summary(data):
    """Print a comprehensive analysis summary"""
    results = data['results']
    
    print("\n" + "="*100)
    print("SAILOR INTERMITTENT MPPI COMPREHENSIVE ANALYSIS")
    print("="*100)
    
    # Print detailed results
    print(f"\n📊 DETAILED RESULTS (50 episodes per resolution):")
    print("-" * 80)
    header = f"{'Resolution':<12} {'Success':<8} {'Eval Calls':<12} {'Time(s)':<8} {'Speedup':<8} {'Reduction':<10} {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for result in results:
        success_str = f"{result['success_rate']:.1%}"
        reduction_str = f"{result['eval_reduction']:.1%}"
        row = f"{result['resolution']:<12} {success_str:<8} {result['eval_calls']:<12} {result['wall_time']:<8.1f} {result['speedup']:<8.2f} {reduction_str:<10} {result['efficiency']:<10.4f}"
        print(row)
    
    # Key insights
    print(f"\n🎯 KEY INSIGHTS:")
    print("-" * 50)
    
    high_res = next((r for r in results if r['resolution'] == 'high'), None)
    low_res = next((r for r in results if r['resolution'] == 'low'), None)
    
    if high_res and low_res:
        eval_reduction = (high_res['eval_calls'] - low_res['eval_calls']) / high_res['eval_calls']
        speedup = high_res['wall_time'] / low_res['wall_time']
        success_diff = abs(high_res['success_rate'] - low_res['success_rate'])
        efficiency_gain = low_res['efficiency'] / high_res['efficiency']
        
        print(f"• Eval calls reduction (high → low): {eval_reduction:.1%}")
        print(f"• Speedup (high → low): {speedup:.2f}x")
        print(f"• Success rate difference: {success_diff:.1%}")
        print(f"• Efficiency gain (low vs high): {efficiency_gain:.1f}x")
        
        if success_diff < 0.05:  # Less than 5% difference
            print("• 🎉 EXCELLENT: Performance maintained with massive efficiency gains!")
        elif success_diff < 0.1:  # Less than 10% difference
            print("• ✅ GREAT: Good performance maintained with significant efficiency gains")
        else:
            print("• ⚠️  TRADE-OFF: Some performance sacrificed for efficiency")
    
    print("\n" + "="*100)

def main():
    # Load results
    json_file = "temporal_scaling/sailor_comparison_complete_results.json"
    data = load_results(json_file)
    
    # Create output directory
    output_dir = Path("temporal_scaling/sailor_analysis_plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Creating SAILOR Intermittent MPPI Analysis Plots")
    print(f"📁 Output directory: {output_dir}")
    
    # Create plots
    comprehensive_plot = create_comprehensive_plots(data, output_dir)
    efficiency_plot = create_efficiency_plot(data, output_dir)
    summary_table = create_summary_table(data, output_dir)
    
    # Print analysis
    print_analysis_summary(data)
    
    print(f"\n🎉 Analysis complete! All plots saved to: {output_dir}")

if __name__ == "__main__":
    main()
