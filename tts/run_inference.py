#!/usr/bin/env python3
"""
Simple SAILOR Inference Script

This script loads trained SAILOR models and runs inference on the environment.

Usage:
    python run_inference.py --task robomimic__can --model_path scratch_dir/logs/robomimic__can/seed42_demos5/seed42 --mode base
    python run_inference.py --task robomimic__can --model_path scratch_dir/logs/robomimic__can/seed42_demos5/seed42 --mode mppi
"""

import argparse
import time
import torch
import numpy as np
import os
import pathlib
import sys
import json
import imageio
from termcolor import cprint

# Add the parent directory to path for imports (since we're in benchmarks folder)
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "sailor/diffusion"))

import sailor.dreamer.tools as tools
from sailor.classes.preprocess import Preprocessor
from sailor.classes.resnet_encoder import ResNetEncoder
from sailor.policies.diffusion_base_policy import DiffusionBasePolicy
from sailor.dreamer.dreamer_class import Dreamer
from sailor.policies.residual_policy import ResidualAgent
from environments.concurrent_envs import ConcurrentEnvs
import environments.wrappers as wrappers


def recursive_update(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and key in base:
            recursive_update(base[key], value)
        else:
            base[key] = value


def make_env(config):
    """Create environment based on config"""
    suite, task = config.task.split("__", 1)
    task = task.lower()
    if suite == "robomimic":
        from environments.robomimic.constants import IMAGE_OBS_KEYS
        from environments.robomimic.env_make import make_env_robomimic
        from environments.robomimic.utils import (
            create_shape_meta, get_robomimic_dataset_path_and_env_meta)

        dataset_path, env_meta = get_robomimic_dataset_path_and_env_meta(
            env_id=task,
            shaped=config.shape_rewards,
            image_size=config.image_size,
            done_mode=config.done_mode,
            datadir=config.datadir,
        )
        shape_meta = create_shape_meta(img_size=config.image_size, include_state=True)

        shape_rewards = config.shape_rewards
        env = make_env_robomimic(
            env_meta,
            IMAGE_OBS_KEYS,
            shape_meta,
            add_state=True,
            reward_shaping=shape_rewards,
            config=config,
            offscreen_render=False,
        )
        env = wrappers.TimeLimit(env, duration=config.time_limit)
        env = wrappers.SelectAction(env, key="action")
        env = wrappers.UUID(env)

    elif suite == "robocasa":
        from environments.robocasa.utils import make_env_robocasa

        env = make_env_robocasa(
            config=config,
            task=task,
            suite=suite,
        )
        env = wrappers.TimeLimit(env, duration=config.time_limit)
        env = wrappers.SelectAction(env, key="action")
        env = wrappers.UUID(env)

    elif suite == "maniskill":
        from environments.maniskill.utils import make_maniskill_env

        env = make_maniskill_env(config, suite=suite, task=task)
        env = wrappers.UUID(env)

    else:
        raise ValueError(f"Unknown env suite {suite}")

    return env


class SAILORInference:
    def __init__(self, config, model_path):
        self.config = config
        self.model_path = pathlib.Path(model_path)
        self.device = config.device
        
        # Setup output directory
        self.setup_output_dir()
        
        # Create environments first (needed for dreamer)
        self.envs = self.create_environments()
        
        # Load models
        self.base_policy = self.load_base_policy()
        self.dreamer_class = self.load_dreamer()
        
        # Video recording
        self.record_videos = True
        self.video_frames = []
        
    def load_base_policy(self):
        """Load the trained diffusion policy"""
        cprint("Loading base diffusion policy...", "cyan")
        
        # Initialize base policy
        if self.config.state_only:
            encoder = None
        else:
            encoder = ResNetEncoder(num_cams=self.config.dp["num_cams"])
        
        preprocessor = Preprocessor(config=self.config)
        base_policy = DiffusionBasePolicy(
            preprocessor=preprocessor,
            encoder=encoder,
            config=self.config,
            device=self.config.device,
            state_dim=self.config.state_dim,
            action_dim=self.config.action_dim,
            name="DP_Inference",
            logger=None,
        )
        
        # Load checkpoint
        ckpt_path = self.model_path / "latest_base_policy.pt"
        if ckpt_path.exists():
            base_policy.trainer.load_checkpoint(str(ckpt_path))
            cprint(f"Loaded base policy from {ckpt_path}", "green")
        else:
            raise FileNotFoundError(f"Base policy checkpoint not found at {ckpt_path}")
            
        return base_policy
    
    def load_dreamer(self):
        """Load the trained Dreamer model with world model and critic"""
        cprint("Loading Dreamer model...", "cyan")
        
        # Create dreamer with base policy
        dreamer_class = Dreamer(
            obs_space=self.envs.observation_space,
            base_policy=self.base_policy,
            config=self.config,
            logger=None,
            dataset=None,
            expert_dataset=None,
        ).to(self.config.device)
        
        # Load checkpoint
        ckpt_path = self.model_path / "latest_residual_checkpoint.pt"
        if ckpt_path.exists():
            dreamer_class.load_checkpoint(str(ckpt_path))
            cprint(f"Loaded Dreamer checkpoint from {ckpt_path}", "green")
        else:
            cprint("Warning: Dreamer checkpoint not found, using untrained world model", "yellow")
            
        return dreamer_class
    
    def create_environments(self):
        """Create evaluation environments"""
        cprint("Creating environments...", "cyan")
        
        suite, task = self.config.task.split("__", 1)
        if suite in ["robomimic", "robocasa"]:
            envs = ConcurrentEnvs(
                config=self.config, env_make=make_env, num_envs=self.config.num_envs
            )
        else:
            raise ValueError(f"Unsupported suite: {suite}")
            
        return envs
    
    def setup_output_dir(self):
        """Setup output directory for saving results"""
        # Create output directory structure similar to existing eval code
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.output_dir = pathlib.Path(f"scratch_dir/inference_results/{self.config.task}/{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "videos").mkdir(exist_ok=True)
        (self.output_dir / "metrics").mkdir(exist_ok=True)
        
        cprint(f"Results will be saved to: {self.output_dir}", "cyan")
    
    def save_video(self, frames, filename, success_frames=None):
        """Save video frames to file"""
        if not frames:
            return
            
        # Convert frames to numpy array and ensure correct shape
        frames = np.array(frames)
        
        # Handle different frame shapes
        if len(frames.shape) == 4:
            # If frames are (num_frames, height, width, channels)
            pass
        elif len(frames.shape) == 5:
            # If frames are (num_frames, batch, height, width, channels)
            frames = frames.squeeze(1)  # Remove batch dimension
        else:
            cprint(f"Warning: Unexpected frame shape {frames.shape}, skipping video save", "yellow")
            return
            
        frames = np.clip(frames, 0, 255).astype(np.uint8)
        
        # Skip success indicator for now to avoid broadcasting issues
        # TODO: Fix success indicator later
        
        video_path = self.output_dir / "videos" / filename
        imageio.mimwrite(
            str(video_path), frames, fps=30, codec="libx264", format="mp4", quality=10
        )
        cprint(f"Saved video to: {video_path}", "green")
    
    def save_metrics(self, metrics, filename):
        """Save metrics to JSON file"""
        # Convert numpy arrays to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        metrics_serializable = convert_numpy(metrics)
        metrics_path = self.output_dir / "metrics" / filename
        with open(metrics_path, 'w') as f:
            json.dump(metrics_serializable, f, indent=2)
        cprint(f"Saved metrics to: {metrics_path}", "green")
    
    def run_base_policy(self, num_episodes=5):
        """Run inference with base diffusion policy only"""
        cprint("\n=== Running Base Diffusion Policy ===", "yellow", attrs=["bold"])
        
        successes = 0
        total_rewards = 0
        episode_data = []
        
        for episode in range(num_episodes):
            episode_seed = episode  # Use episode number as seed for deterministic evaluation
            cprint(f"Episode {episode + 1}/{num_episodes} (Seed: {episode_seed})", "cyan")
            
            # Set seed for deterministic episodes
            tools.set_seed_everywhere(episode_seed)
            
            # Reset environment
            obs = self.envs.reset()
            self.base_policy.reset()
            
            episode_reward = 0
            episode_success = False
            step = 0
            episode_frames = []
            episode_success_frames = []
            
            # Run episode
            while step < self.config.time_limit:
                # Get action from base policy
                action = self.base_policy.get_action(obs)
                
                # Record video frames if available
                if self.record_videos and "agentview_image" in obs:
                    frame = obs["agentview_image"]
                    if isinstance(frame, torch.Tensor):
                        frame = frame.cpu().numpy()
                    

                    
                    episode_frames.append(frame)
                    episode_success_frames.append(episode_success)
                
                # Step environment
                obs, reward, done, info = self.envs.step(action)
                
                episode_reward += reward
                step += 1
                
                # Check success
                if info.get("success", False):
                    episode_success = True
                
                if done:
                    break
            
            # Record results
            if episode_success:
                successes += 1
            total_rewards += episode_reward
            
            # Save episode video
            if self.record_videos and episode_frames:
                video_filename = f"base_policy_episode_{episode+1}_seed_{episode_seed}_success_{episode_success}.mp4"
                self.save_video(episode_frames, video_filename, episode_success_frames)
            
            episode_data.append({
                'episode': episode + 1,
                'seed': episode_seed,
                'steps': step,
                'reward': episode_reward,
                'success': episode_success
            })
            
            cprint(f"  Steps: {step}, Reward: {episode_reward.item():.2f}, Success: {episode_success}", "white")
        
        success_rate = successes / num_episodes
        avg_reward = total_rewards / num_episodes
        
        # Save metrics
        metrics = {
            'policy_type': 'base',
            'task': self.config.task,
            'model_path': str(self.model_path),
            'device': self.device,
            'timestamp': time.strftime("%Y%m%d_%H%M%S"),
            'num_episodes': num_episodes,
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'episodes': episode_data
        }
        self.save_metrics(metrics, "base_policy_metrics.json")
        
        cprint(f"\nBase Policy Results:", "green")
        cprint(f"  Success Rate: {success_rate:.2%} ({successes}/{num_episodes})", "green")
        cprint(f"  Average Reward: {avg_reward.item():.2f}", "green")
        
        return success_rate, avg_reward
    
    def run_mppi_policy(self, num_episodes=5):
        """Run inference with MPPI-enhanced policy"""
        cprint("\n=== Running MPPI-Enhanced Policy ===", "yellow", attrs=["bold"])
        
        # Create MPPI agent
        mppi_agent = ResidualAgent(
            agent=self.dreamer_class,
            add_acts=True,
        )
        
        successes = 0
        total_rewards = 0
        episode_data = []
        
        for episode in range(num_episodes):
            episode_seed = episode  # Use episode number as seed for deterministic evaluation
            cprint(f"Episode {episode + 1}/{num_episodes} (Seed: {episode_seed})", "cyan")
            
            # Set seed for deterministic episodes
            tools.set_seed_everywhere(episode_seed)
            
            # Reset environment
            obs = self.envs.reset()
            mppi_agent.reset()
            
            episode_reward = 0
            episode_success = False
            step = 0
            episode_frames = []
            episode_success_frames = []
            
            # Run episode
            while step < self.config.time_limit:
                # Get action from MPPI policy
                action_dict = mppi_agent.get_action(obs)
                
                # Handle different action formats
                if isinstance(action_dict, dict):
                    if "base_action" in action_dict and "residual_action" in action_dict:
                        action = np.clip(
                            action_dict["base_action"] + action_dict["residual_action"], -1, 1
                        )
                    else:
                        # If action_dict doesn't have expected keys, use the action key or first value
                        action = action_dict.get("action", list(action_dict.values())[0])
                        action = np.clip(action, -1, 1)
                else:
                    # ResidualAgent returns action directly as numpy array
                    action = np.clip(action_dict, -1, 1)
                
                # Record video frames if available
                if self.record_videos and "agentview_image" in obs:
                    frame = obs["agentview_image"]
                    if isinstance(frame, torch.Tensor):
                        frame = frame.cpu().numpy()
                    episode_frames.append(frame)
                    episode_success_frames.append(episode_success)
                
                # Step environment
                obs, reward, done, info = self.envs.step(action)
                
                episode_reward += reward
                step += 1
                
                # Check success
                if info.get("success", False):
                    episode_success = True
                
                if done:
                    break
            
            # Record results
            if episode_success:
                successes += 1
            total_rewards += episode_reward
            
            # Save episode video
            if self.record_videos and episode_frames:
                video_filename = f"mppi_policy_episode_{episode+1}_seed_{episode_seed}_success_{episode_success}.mp4"
                self.save_video(episode_frames, video_filename, episode_success_frames)
            
            episode_data.append({
                'episode': episode + 1,
                'seed': episode_seed,
                'steps': step,
                'reward': episode_reward,
                'success': episode_success
            })
            
            cprint(f"  Steps: {step}, Reward: {episode_reward.item():.2f}, Success: {episode_success}", "white")
        
        success_rate = successes / num_episodes
        avg_reward = total_rewards / num_episodes
        
        # Save metrics
        metrics = {
            'policy_type': 'mppi',
            'task': self.config.task,
            'model_path': str(self.model_path),
            'device': self.device,
            'timestamp': time.strftime("%Y%m%d_%H%M%S"),
            'num_episodes': num_episodes,
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'episodes': episode_data
        }
        self.save_metrics(metrics, "mppi_policy_metrics.json")
        
        cprint(f"\nMPPI Policy Results:", "green")
        cprint(f"  Success Rate: {success_rate:.2%} ({successes}/{num_episodes})", "green")
        cprint(f"  Average Reward: {avg_reward.item():.2f}", "green")
        
        return success_rate, avg_reward
    
    def run_inference(self, mode="mppi", num_episodes=5):
        """Run inference with specified mode"""
        cprint("Starting SAILOR Inference", "cyan", attrs=["bold"])
        cprint(f"Task: {self.config.task}", "cyan")
        cprint(f"Model Path: {self.model_path}", "cyan")
        cprint(f"Mode: {mode.upper()}", "cyan")
        cprint(f"Device: {self.device}", "cyan")
        
        if mode.lower() == "base":
            return self.run_base_policy(num_episodes)
        elif mode.lower() == "mppi":
            return self.run_mppi_policy(num_episodes)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'base' or 'mppi'")


def load_config_from_checkpoint(config_path):
    """Load configuration from checkpoint directory"""
    import ruamel.yaml as yaml
    import argparse
    
    # Load the checkpoint config file
    yaml_loader = yaml.YAML(typ='safe', pure=True)
    with open(config_path, 'r') as f:
        config_dict = yaml_loader.load(f)
    
    # Create a config object that supports both attribute and dictionary access
    class Config:
        def __init__(self, data):
            for key, value in data.items():
                if isinstance(value, dict):
                    setattr(self, key, Config(value))
                else:
                    setattr(self, key, value)
        
        def __getitem__(self, key):
            return getattr(self, key)
        
        def __setitem__(self, key, value):
            setattr(self, key, value)
        
        def __contains__(self, key):
            return hasattr(self, key)
        
        def items(self):
            return {k: getattr(self, k) for k in self.__dict__}.items()
        
        def keys(self):
            return self.__dict__.keys()
        
        def values(self):
            return self.__dict__.values()
        
        def __iter__(self):
            return iter(self.__dict__)
        
        def __len__(self):
            return len(self.__dict__)
    
    return Config(config_dict)


def main():
    parser = argparse.ArgumentParser(description="SAILOR Inference")
    parser.add_argument("--task", type=str, required=False, default="robomimic__can", help="Task name (e.g., robomimic__can)")
    parser.add_argument("--model_path", type=str, required=False, default="scratch_dir/logs/robomimic__can/seed42_demos5/seed42", help="Path to trained model directory")
    parser.add_argument("--mode", type=str, default="mppi", choices=["base", "mppi"], help="Inference mode")
    parser.add_argument("--num_episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    
    args = parser.parse_args()
    
    # Load configuration from checkpoint
    config_path = os.path.join(args.model_path, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    config = load_config_from_checkpoint(config_path)
    config.device = args.device
    config.num_envs = 1  # Use single environment for inference
    
    # Set state_dim and action_dim for robomimic can task
    if config.task == "robomimic__can":
        config.state_dim = 9  # robot0_eef_pos(3) + robot0_eef_quat(4) + robot0_gripper_qpos(2)
        config.action_dim = 7  # 7-DoF robot arm actions
        config.num_actions = 7  # 7-DoF robot arm actions
    else:
        # For other tasks, you may need to set these based on the specific task
        print(f"Warning: state_dim and action_dim not set for task {config.task}")
        print("You may need to set these manually based on the task requirements")
    
    # Create inference runner
    inference = SAILORInference(config, args.model_path)
    
    # Run inference
    success_rate, avg_reward = inference.run_inference(
        mode=args.mode,
        num_episodes=args.num_episodes
    )
    
    cprint(f"\nInference completed!", "green", attrs=["bold"])
    cprint(f"Final Results - Success Rate: {success_rate:.2%}, Avg Reward: {avg_reward.item():.2f}", "green")


if __name__ == "__main__":
    main() 