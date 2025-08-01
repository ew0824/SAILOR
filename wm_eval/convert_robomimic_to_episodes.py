#!/usr/bin/env python3
"""
Convert robomimic HDF5 datasets to pickle format for WM evaluation
"""

import h5py
import numpy as np
import pickle as pkl
import argparse
from pathlib import Path
from termcolor import cprint
import random


def extract_state_vector(obs_dict):
    """Extract state vector from observation dictionary"""
    state_keys = [
        'robot0_eef_pos', 'robot0_eef_quat', 'robot0_eef_vel_ang', 'robot0_eef_vel_lin',
        'robot0_gripper_qpos', 'robot0_gripper_qvel', 'robot0_joint_pos', 'robot0_joint_vel'
    ]
    
    state_parts = []
    for key in state_keys:
        if key in obs_dict:
            data = obs_dict[key][:]
            if len(data.shape) == 1:
                state_parts.append(data.reshape(-1, 1))
            else:
                state_parts.append(data)
    
    if state_parts:
        return np.concatenate(state_parts, axis=1)
    else:
        # Fallback: use object state if available
        if 'object' in obs_dict:
            return obs_dict['object'][:]
        else:
            # Create dummy state
            seq_len = list(obs_dict.values())[0].shape[0]
            return np.zeros((seq_len, 39))  # Default state dim


def convert_demo_to_episode(demo_group):
    """Convert a single demo to episode format"""
    obs = demo_group['obs']
    actions = demo_group['actions'][:]
    
    # Get sequence length
    seq_len = actions.shape[0]
    
    # Extract state vector and truncate to match checkpoint expectations
    state = extract_state_vector(obs)
    # Truncate to first 9 dimensions to match checkpoint
    state = state[:, :9]
    
    # Get images (convert to uint8 if needed)
    agentview_image = obs['agentview_image'][:]
    robot0_eye_in_hand_image = obs['robot0_eye_in_hand_image'][:]
    
    # Ensure images are uint8 in range [0, 255]
    if agentview_image.max() <= 1.0:
        agentview_image = (agentview_image * 255).astype(np.uint8)
    if robot0_eye_in_hand_image.max() <= 1.0:
        robot0_eye_in_hand_image = (robot0_eye_in_hand_image * 255).astype(np.uint8)
    
    # Create episode flags (use float instead of bool to avoid tensor operation issues)
    is_first = np.zeros(seq_len, dtype=np.float32)
    is_first[0] = 1.0
    
    is_last = np.zeros(seq_len, dtype=np.float32)
    is_last[-1] = 1.0
    
    # Check if dones exist, otherwise use is_last
    if 'dones' in demo_group:
        dones = demo_group['dones'][:]
        is_terminal = dones.astype(np.float32)
    else:
        is_terminal = is_last.copy()
    
    # Create episode dictionary with lists (as expected by reconstruct_video.py)
    # Ensure all data is float32 to avoid dtype issues
    episode = {
        'state': [state[i].astype(np.float32) for i in range(seq_len)],
        'agentview_image': [agentview_image[i] for i in range(seq_len)],
        'robot0_eye_in_hand_image': [robot0_eye_in_hand_image[i] for i in range(seq_len)],
        'action': [actions[i].astype(np.float32) for i in range(seq_len)],
        'is_first': [is_first[i] for i in range(seq_len)],
        'is_last': [is_last[i] for i in range(seq_len)],
        'is_terminal': [is_terminal[i] for i in range(seq_len)]
    }
    
    return episode


def main():
    parser = argparse.ArgumentParser(description="Convert robomimic HDF5 to episodes pickle")
    parser.add_argument("--input_hdf5", type=str, required=True,
                       help="Path to robomimic HDF5 file")
    parser.add_argument("--output_pkl", type=str, required=True,
                       help="Output pickle file path")
    parser.add_argument("--max_episodes", type=int, default=10,
                       help="Maximum number of episodes to convert")
    parser.add_argument("--random_seed", type=int, default=42,
                       help="Random seed for episode selection")
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Load HDF5 file
    cprint(f"Loading HDF5 file: {args.input_hdf5}", "green")
    
    with h5py.File(args.input_hdf5, 'r') as f:
        # Get all demo keys
        demo_keys = [k for k in f['data'].keys() if k.startswith('demo_')]
        cprint(f"Found {len(demo_keys)} demonstrations", "yellow")
        
        # Randomly select episodes
        selected_demos = random.sample(demo_keys, min(args.max_episodes, len(demo_keys)))
        cprint(f"Converting {len(selected_demos)} episodes", "yellow")
        
        episodes = {}
        
        for i, demo_key in enumerate(selected_demos):
            cprint(f"Converting {demo_key} ({i+1}/{len(selected_demos)})", "blue")
            
            try:
                demo_group = f['data'][demo_key]
                episode = convert_demo_to_episode(demo_group)
                episodes[demo_key] = episode
                
                # Print episode info
                seq_len = len(episode['action'])
                state_dim = episode['state'][0].shape[0]
                img_shape = episode['agentview_image'][0].shape
                print(f"  Sequence length: {seq_len}")
                print(f"  State dimension: {state_dim}")
                print(f"  Image shape: {img_shape}")
                
            except Exception as e:
                print(f"  Error converting {demo_key}: {e}")
                continue
    
    # Save episodes
    output_path = Path(args.output_pkl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pkl.dump(episodes, f)
    
    cprint(f"Saved {len(episodes)} episodes to {output_path}", "green")
    
    # Print summary
    if episodes:
        sample_episode = list(episodes.values())[0]
        print(f"\nSample episode structure:")
        for key, value in sample_episode.items():
            if isinstance(value, list) and len(value) > 0:
                if isinstance(value[0], np.ndarray):
                    print(f"  {key}: list of {len(value)} arrays, shape {value[0].shape}")
                else:
                    print(f"  {key}: list of {len(value)} items, type {type(value[0])}")


if __name__ == "__main__":
    main() 