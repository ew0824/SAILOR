#!/usr/bin/env python3

"""
Large-Scale WM Evaluation: Use more episodes for better statistical significance
"""

"""INCORRECT DO NOT RUN"""

import subprocess
import argparse
import os
from pathlib import Path

def run_large_scale_evaluation(network_size, max_episodes=50):
    """Run evaluation with more episodes for better statistics"""
    
    print(f"🚀 Running large-scale evaluation for {network_size}-dim network")
    print(f"📊 Using {max_episodes} episodes (vs current 5)")
    
    # Convert more episodes
    print(f"\n📹 Converting {max_episodes} episodes from robomimic dataset...")
    subprocess.run([
        "python", "eval/convert_robomimic_to_episodes.py",
        "--input_hdf5", "datasets/robomimic_datasets/can/ph/image_64_shaped_done1_v141.hdf5",
        "--output_pkl", f"eval/episodes/can_episodes_large_{max_episodes}.pkl",
        "--max_episodes", str(max_episodes),
        "--random_seed", "42"
    ], check=True)
    
    # Run reconstruction for all checkpoints of this network size
    checkpoints = []
    if network_size == "256":
        checkpoints = ["r0", "r1", "r2"]
    elif network_size == "384":
        checkpoints = ["r0", "r1", "r2"]
    elif network_size == "768":
        checkpoints = ["r0", "r1", "r2"]
    
    for checkpoint in checkpoints:
        print(f"\n🎬 Reconstructing {network_size}_{checkpoint} with {max_episodes} episodes...")
        
        # Create output directory
        output_dir = f"eval/results/{network_size}/{checkpoint}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Run reconstruction
        subprocess.run([
            "export", "PYTHONPATH=$PYTHONPATH:$(pwd)", "&&",
            "python", "eval/reconstruct_video.py",
            "--checkpoint", f"eval/checkpoints/{network_size}/{network_size}_{checkpoint}_latest_residual_checkpoint.pt",
            "--episodes", f"eval/episodes/can_episodes_large_{max_episodes}.pkl",
            "--output_dir", output_dir,
            "--max_episodes", str(max_episodes),
            "--device", "cuda:0",
            "--image_size", "64",
            "--state_dim", "9"
        ], shell=True, check=True)
        
        # Run quality evaluation
        print(f"📊 Computing quality metrics for {network_size}_{checkpoint}...")
        subprocess.run([
            "python", "eval/eval_video_quality.py",
            "--eval_dir", output_dir,
            "--output", f"{output_dir}/quality_metrics.json",
            "--device", "cuda:0"
        ], check=True)
        
        print(f"✅ Completed {network_size}_{checkpoint} evaluation")
    
    print(f"\n🎉 Large-scale evaluation complete for {network_size}-dim network!")
    print(f"📈 Evaluated {max_episodes} episodes per checkpoint")
    print(f"📊 Total videos: {max_episodes} × {len(checkpoints)} × 4 = {max_episodes * len(checkpoints) * 4} videos")

def main():
    parser = argparse.ArgumentParser(description="Run large-scale WM evaluation")
    parser.add_argument("--network_size", choices=["256", "384", "768"], required=True,
                       help="Network size to evaluate")
    parser.add_argument("--max_episodes", type=int, default=50,
                       help="Number of episodes to evaluate (default: 50)")
    
    args = parser.parse_args()
    
    print(f"🎯 Large-Scale WM Evaluation")
    print(f"🔧 Network Size: {args.network_size}")
    print(f"📊 Episodes: {args.max_episodes}")
    print(f"📈 Improvement: {args.max_episodes/5:.1f}x more data than current evaluation\n")
    
    run_large_scale_evaluation(args.network_size, args.max_episodes)

if __name__ == "__main__":
    main()