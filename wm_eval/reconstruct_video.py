#!/usr/bin/env python3
"""
Simple script to load WM checkpoint and reconstruct videos
Saves original and reconstructed videos to eval/ directory
"""

import torch
import numpy as np
import pickle as pkl
import cv2
import os
import argparse
from pathlib import Path
from termcolor import cprint
import gym

from sailor.dreamer.dreamer_class import Dreamer
from sailor.dreamer import tools


def create_obs_space(config):
    """Create observation space for loading dreamer"""
    if config.state_only:
        return gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, (config.state_dim,)),
            'is_first': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
            'is_last': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
            'is_terminal': gym.spaces.Box(0, 1, (1,), dtype=np.float32)
        })
    else:
        return gym.spaces.Dict({
            'state': gym.spaces.Box(-np.inf, np.inf, (config.state_dim,)),
            'agentview_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
            'robot0_eye_in_hand_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
            'is_first': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
            'is_last': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
            'is_terminal': gym.spaces.Box(0, 1, (1,), dtype=np.float32)
        })


def load_dreamer(checkpoint_path, config):
    """Load dreamer model from checkpoint"""
    cprint(f"Loading checkpoint: {checkpoint_path}", "green")
    
    obs_space = create_obs_space(config)
    dreamer = Dreamer(
        obs_space=obs_space,
        base_policy=None,
        config=config,
        logger=None,
        dataset=None,
        expert_dataset=None,
    ).to(config.device)
    
    dreamer.load_checkpoint(checkpoint_path)
    dreamer.eval()
    return dreamer


def save_video(frames, path, fps=10):
    """Save frames as video"""
    if len(frames) == 0:
        return
    
    # Ensure frames are uint8 and in correct range
    if frames.dtype != np.uint8:
        frames = np.clip(frames * 255, 0, 255).astype(np.uint8)
    
    h, w, c = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    
    for frame in frames:
        if c == 3:  # RGB to BGR for opencv
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        writer.write(frame)
    
    writer.release()
    print(f"Saved video: {path}")


def reconstruct_episode(dreamer, episode, ep_name, output_dir):
    """Reconstruct a single episode and save videos"""
    cprint(f"Reconstructing episode: {ep_name}", "yellow")
    
    # Convert episode to tensors
    episode_data = {}
    for key, value in episode.items():
        if key in ['is_first', 'is_last', 'is_terminal']:
            # Ensure boolean flags are float32, not bool
            stacked_value = np.stack(value).astype(np.float32)
        else:
            stacked_value = np.stack(value)
        episode_data[key] = torch.tensor(stacked_value, device=dreamer._config.device).unsqueeze(0)
    
    seq_len = episode_data['state'].shape[1]
    print(f"Episode length: {seq_len}")
    
    # Skip if state_only mode (no images to reconstruct)
    if dreamer._config.state_only:
        print("Skipping video reconstruction (state_only mode)")
        return
    
    with torch.no_grad():
        # Preprocess data
        data = dreamer._wm.preprocess(episode_data)
        
        # Encode observations
        embed = dreamer._wm.encoder(data)
        
        # Get posterior states
        post, _ = dreamer._wm.dynamics.observe(embed, data["action"], data["is_first"])
        
        # Get features
        feat = dreamer._wm.dynamics.get_feat(post)
        
        # Decode reconstructions
        reconstructions = dreamer._wm.heads["decoder"](feat)
        
        # Extract original and reconstructed videos
        cameras = ['agentview_image', 'robot0_eye_in_hand_image']
        
        for camera in cameras:
            if camera in data and camera in reconstructions:
                # Original video (B, T, H, W, C)
                original = data[camera].squeeze(0).cpu().numpy()  # Remove batch dim
                
                # Reconstructed video
                recon_dist = reconstructions[camera]
                reconstructed = recon_dist.mode().squeeze(0).cpu().numpy()  # Remove batch dim
                
                # Ensure correct format and range
                if original.max() <= 1.0:
                    original = (original * 255).astype(np.uint8)
                if reconstructed.max() <= 1.0:
                    reconstructed = (reconstructed * 255).astype(np.uint8)
                
                # Save videos
                original_path = output_dir / f"{ep_name}_{camera}_original.mp4"
                recon_path = output_dir / f"{ep_name}_{camera}_reconstructed.mp4"
                
                save_video(original, original_path)
                save_video(reconstructed, recon_path)
                
                # Compute simple MSE for quick check
                mse = np.mean((original.astype(float) - reconstructed.astype(float)) ** 2)
                print(f"  {camera} MSE: {mse:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Reconstruct videos from WM checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to latest_residual_checkpoint.pt")
    parser.add_argument("--episodes", type=str, required=True,
                       help="Path to episodes pickle file")
    parser.add_argument("--output_dir", type=str, default="eval",
                       help="Output directory for videos")
    parser.add_argument("--max_episodes", type=int, default=5,
                       help="Maximum number of episodes to process")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Device to use")
    
    # Add simple config parameters that we need
    parser.add_argument("--state_only", action="store_true",
                       help="State only mode (no images)")
    parser.add_argument("--image_size", type=int, default=64,
                       help="Image size")
    parser.add_argument("--state_dim", type=int, default=39,
                       help="State dimension")
    
    args = parser.parse_args()
    
    # Create simple config object
    class SimpleConfig:
        def __init__(self, args):
            self.device = args.device
            self.state_only = args.state_only
            self.image_size = args.image_size
            self.state_dim = args.state_dim
            
            # Detect network size from checkpoint path
            checkpoint_path = args.checkpoint
            if "256" in checkpoint_path:
                network_size = 256
                cnn_depth = 16
                dyn_discrete = 16
            elif "384" in checkpoint_path:
                network_size = 384
                cnn_depth = 24
                dyn_discrete = 24
            elif "512" in checkpoint_path:
                network_size = 512
                cnn_depth = 32
                dyn_discrete = 32
            elif "768" in checkpoint_path:
                network_size = 768
                cnn_depth = 48
                dyn_discrete = 48
            elif "1024" in checkpoint_path:
                network_size = 1024
                cnn_depth = 64
                dyn_discrete = 64
            else:
                # Default to 256
                network_size = 256
                cnn_depth = 16
                dyn_discrete = 16
            
            print(f"Detected network size: {network_size} (CNN depth: {cnn_depth}, discrete: {dyn_discrete})")
            
            # Add default dreamer parameters
            self.precision = 32
            self.dyn_stoch = 32
            self.dyn_deter = network_size
            self.dyn_hidden = network_size
            self.dyn_rec_depth = 1
            self.dyn_discrete = dyn_discrete
            self.act = 'SiLU'
            self.norm = True
            self.dyn_mean_act = 'none'
            self.dyn_std_act = 'sigmoid2'
            self.dyn_min_std = 0.1
            self.unimix_ratio = 0.01
            self.initial = 'learned'
            self.num_actions = 7  # default for robotic tasks
            self.pred_horizon = 8
            self.units = network_size
            # Add missing parameters
            self.log_every = 50
            self.action_repeat = 1
            self.compile = True
            self.batch_size = 16
            self.batch_length = 32
            self.model_lr = 1e-4
            self.opt_eps = 1e-8
            self.grad_clip = 1000
            self.opt = 'adam'
            self.weight_decay = 0.0
            self.reward_EMA = True
            # Configuration dicts
            self.encoder = {
                'mlp_keys': '.*state.*', 
                'cnn_keys': '.*image.*', 
                'act': 'SiLU', 
                'norm': True, 
                'cnn_depth': cnn_depth, 
                'kernel_size': 4, 
                'minres': 4, 
                'mlp_layers': 5, 
                'mlp_units': 1024, 
                'symlog_inputs': True
            }
            self.decoder = {
                'mlp_keys': '.*state.*', 
                'cnn_keys': '.*image.*', 
                'act': 'SiLU', 
                'norm': True, 
                'cnn_depth': cnn_depth, 
                'kernel_size': 4, 
                'minres': 4, 
                'mlp_layers': 5, 
                'mlp_units': 1024, 
                'cnn_sigmoid': False, 
                'image_dist': 'mse', 
                'vector_dist': 'symlog_mse', 
                'outscale': 1.0
            }
            self.critic = {
                'num_models': 5, 
                'num_subsample': 2, 
                'layers': 2, 
                'dist': 'normal_std_fixed', 
                'slow_target': True, 
                'slow_target_update': 1, 
                'slow_target_fraction': 0.02, 
                'lr': 3e-5, 
                'eps': 1e-5, 
                'grad_clip': 100.0, 
                'outscale': 0.0
            }
            self.reward_head = {
                'layers': 2, 
                'dist': 'normal_std_fixed', 
                'outscale': 0.0
            }
            self.cont_head = {
                'layers': 2, 
                'loss_scale': 1.0, 
                'outscale': 1.0
            }
            self.train_dp_mppi_params = {
                'discrim_state_only': True
            }
            self.grad_heads = ['decoder']
            self.kl_free = 1.0
            self.dyn_scale = 0.5
            self.rep_scale = 0.1
            self.discount = 0.99
    
    config = SimpleConfig(args)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Load episodes
    with open(args.episodes, 'rb') as f:
        episodes = pkl.load(f)
    
    cprint(f"Loaded {len(episodes)} episodes", "green")
    
    # Load dreamer
    dreamer = load_dreamer(args.checkpoint, config)
    
    # Process episodes
    episode_keys = list(episodes.keys())[:args.max_episodes]
    
    for i, ep_key in enumerate(episode_keys):
        try:
            reconstruct_episode(dreamer, episodes[ep_key], f"ep_{i:03d}", output_dir)
        except Exception as e:
            print(f"Error processing episode {ep_key}: {e}")
            continue
    
    cprint(f"Done! Videos saved to {output_dir}", "green")


if __name__ == "__main__":
    main() 