#!/usr/bin/env python3
"""
Simple script to evaluate video reconstruction quality
Computes MSE, PSNR, SSIM, LPIPS between original and reconstructed videos
"""

import cv2
import numpy as np
import argparse
import json
from pathlib import Path
from termcolor import cprint
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import torchvision.transforms as transforms

try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("LPIPS not available. Install with: pip install lpips")


def load_video(video_path):
    """Load video as numpy array (T, H, W, C)"""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Convert BGR to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    
    cap.release()
    return np.array(frames)


def compute_mse(original, reconstructed):
    """Compute Mean Squared Error"""
    return np.mean((original.astype(float) - reconstructed.astype(float)) ** 2)


def compute_psnr_video(original, reconstructed):
    """Compute PSNR for entire video"""
    psnr_scores = []
    for i in range(len(original)):
        score = psnr(original[i], reconstructed[i], data_range=255)
        psnr_scores.append(score)
    return np.mean(psnr_scores)


def compute_ssim_video(original, reconstructed):
    """Compute SSIM for entire video"""
    ssim_scores = []
    for i in range(len(original)):
        # Convert to grayscale for SSIM (or use multichannel=True)
        score = ssim(original[i], reconstructed[i], multichannel=True, channel_axis=-1, data_range=255)
        ssim_scores.append(score)
    return np.mean(ssim_scores)


def compute_lpips_video(original, reconstructed, device='cuda'):
    """Compute LPIPS for entire video"""
    if not LPIPS_AVAILABLE:
        return None
    
    # Initialize LPIPS
    lpips_model = lpips.LPIPS(net='alex').to(device)
    
    # Convert to tensors and normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    lpips_scores = []
    with torch.no_grad():
        for i in range(len(original)):
            # Convert frames to tensors
            orig_tensor = transform(original[i]).unsqueeze(0).to(device)
            recon_tensor = transform(reconstructed[i]).unsqueeze(0).to(device)
            
            # Compute LPIPS
            score = lpips_model(orig_tensor, recon_tensor)
            lpips_scores.append(score.item())
    
    return np.mean(lpips_scores)


def evaluate_video_pair(original_path, reconstructed_path, device='cuda'):
    """Evaluate a pair of original and reconstructed videos"""
    print(f"Evaluating: {original_path.name} vs {reconstructed_path.name}")
    
    # Load videos
    original = load_video(original_path)
    reconstructed = load_video(reconstructed_path)
    
    # Check if videos have same length
    min_len = min(len(original), len(reconstructed))
    if len(original) != len(reconstructed):
        print(f"  Warning: Video lengths differ ({len(original)} vs {len(reconstructed)}). Using first {min_len} frames.")
        original = original[:min_len]
        reconstructed = reconstructed[:min_len]
    
    if min_len == 0:
        print("  Error: Empty video(s)")
        return None
    
    # Ensure same spatial dimensions
    if original.shape[1:] != reconstructed.shape[1:]:
        print(f"  Warning: Different spatial dimensions. Resizing reconstructed to match original.")
        h, w = original.shape[1:3]
        reconstructed_resized = []
        for frame in reconstructed:
            resized_frame = cv2.resize(frame, (w, h))
            reconstructed_resized.append(resized_frame)
        reconstructed = np.array(reconstructed_resized)
    
    # Compute metrics
    metrics = {}
    
    # MSE
    metrics['mse'] = compute_mse(original, reconstructed)
    
    # PSNR
    metrics['psnr'] = compute_psnr_video(original, reconstructed)
    
    # SSIM
    metrics['ssim'] = compute_ssim_video(original, reconstructed)
    
    # LPIPS
    if LPIPS_AVAILABLE:
        try:
            metrics['lpips'] = compute_lpips_video(original, reconstructed, device)
        except Exception as e:
            print(f"  LPIPS computation failed: {e}")
            metrics['lpips'] = None
    else:
        metrics['lpips'] = None
    
    print(f"  MSE: {metrics['mse']:.2f}")
    print(f"  PSNR: {metrics['psnr']:.2f} dB")
    print(f"  SSIM: {metrics['ssim']:.4f}")
    if metrics['lpips'] is not None:
        print(f"  LPIPS: {metrics['lpips']:.4f}")
    
    return metrics


def find_video_pairs(eval_dir):
    """Find pairs of original and reconstructed videos"""
    eval_path = Path(eval_dir)
    
    # Find all video files
    original_videos = list(eval_path.glob("*_original.mp4"))
    
    pairs = []
    for orig_path in original_videos:
        # Find corresponding reconstructed video
        base_name = orig_path.name.replace("_original.mp4", "")
        recon_path = eval_path / f"{base_name}_reconstructed.mp4"
        
        if recon_path.exists():
            pairs.append((orig_path, recon_path))
        else:
            print(f"Warning: No reconstructed video found for {orig_path.name}")
    
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Evaluate video reconstruction quality")
    parser.add_argument("--eval_dir", type=str, default="eval",
                       help="Directory containing original and reconstructed videos")
    parser.add_argument("--output", type=str, default="eval/video_quality_metrics.json",
                       help="Output file for metrics")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device for LPIPS computation")
    
    args = parser.parse_args()
    
    eval_dir = Path(args.eval_dir)
    if not eval_dir.exists():
        print(f"Error: Directory {eval_dir} does not exist")
        return
    
    # Find video pairs
    video_pairs = find_video_pairs(eval_dir)
    if not video_pairs:
        print("No video pairs found!")
        return
    
    cprint(f"Found {len(video_pairs)} video pairs", "green")
    
    # Evaluate all pairs
    all_metrics = {}
    
    for orig_path, recon_path in video_pairs:
        pair_name = orig_path.name.replace("_original.mp4", "")
        metrics = evaluate_video_pair(orig_path, recon_path, args.device)
        
        if metrics is not None:
            all_metrics[pair_name] = metrics
    
    # Compute summary statistics
    if all_metrics:
        summary = {}
        metric_names = ['mse', 'psnr', 'ssim', 'lpips']
        
        for metric in metric_names:
            values = [m[metric] for m in all_metrics.values() if m[metric] is not None]
            if values:
                summary[metric] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values)
                }
        
        all_metrics['summary'] = summary
        
        # Print summary
        cprint("\nSUMMARY METRICS:", "green", attrs=["bold"])
        for metric, stats in summary.items():
            print(f"{metric.upper()}:")
            print(f"  Mean: {stats['mean']:.4f} ± {stats['std']:.4f}")
            print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            print(f"  Count: {stats['count']}")
        
        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        
        cprint(f"\nResults saved to {output_path}", "green")
        
        # Quick correlation analysis hint
        print("\nFor correlation analysis, focus on:")
        print("- Lower MSE = Better reconstruction")
        print("- Higher PSNR = Better reconstruction") 
        print("- Higher SSIM = Better reconstruction")
        print("- Lower LPIPS = Better perceptual quality")
    
    else:
        print("No metrics computed!")


if __name__ == "__main__":
    main() 