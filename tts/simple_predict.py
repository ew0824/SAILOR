#!/usr/bin/env python3
"""
Simple Action Sequence Prediction
Loads episode 66 and predicts action sequences from different model sizes at specific timesteps.
Uses official SAILOR models and inference pattern.
"""

import pickle
import numpy as np
import torch
import json
from pathlib import Path
import sys
import os
import yaml

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add sailor/diffusion to path for data4robotics import
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sailor", "diffusion"))

from sailor.dreamer.dreamer_class import Dreamer
from sailor.policies.diffusion_base_policy import DiffusionBasePolicy
from sailor.classes.preprocess import Preprocessor
from sailor.classes.resnet_encoder import ResNetEncoder


def load_config_from_checkpoint(config_path):
    """Load config from checkpoint directory"""
    with open(config_path, 'r') as f:
        config_data = yaml.safe_load(f)
    
    # Handle hierarchical config format
    if 'defaults' in config_data:
        config_data = config_data['defaults']
    
    class Config:
        def __init__(self, data):
            for key, value in data.items():
                setattr(self, key, value)
        
        def __getitem__(self, key):
            return getattr(self, key)
        
        def __setitem__(self, key, value):
            setattr(self, key, value)
        
        def __contains__(self, key):
            return hasattr(self, key)
        
        def items(self):
            return {k: getattr(self, k) for k in dir(self) if not k.startswith('_')}.items()
        
        def keys(self):
            return {k: getattr(self, k) for k in dir(self) if not k.startswith('_')}.keys()
        
        def values(self):
            return {k: getattr(self, k) for k in dir(self) if not k.startswith('_')}.values()
        
        def __iter__(self):
            return iter(self.keys())
        
        def __len__(self):
            return len(self.keys())
    
    return Config(config_data)


def load_model(model_dir: str, device: str = "cuda:0"):
    """Load a complete SAILOR model from the models directory."""
    print(f"🔄 Loading model from {model_dir}...")
    
    # Load config
    config_path = Path(model_dir) / "configs.yaml"
    config = load_config_from_checkpoint(config_path)
    config.device = device
    
    # Detect network size from model directory
    model_name = Path(model_dir).name
    if "256" in model_name:
        network_size = 256
        cnn_depth = 16
        dyn_discrete = 16
    elif "384" in model_name:
        network_size = 384
        cnn_depth = 24
        dyn_discrete = 24
    elif "512" in model_name:
        network_size = 512
        cnn_depth = 32
        dyn_discrete = 32
    elif "768" in model_name:
        network_size = 768
        cnn_depth = 48
        dyn_discrete = 48
    elif "1024" in model_name:
        network_size = 1024
        cnn_depth = 64
        dyn_discrete = 64
    
    print(f"Detected network size: {network_size} (CNN depth: {cnn_depth}, discrete: {dyn_discrete})")
    
    # Update config with detected parameters
    config.dyn_deter = network_size
    config.dyn_hidden = network_size
    config.dyn_discrete = dyn_discrete
    config.units = network_size
    config.encoder['cnn_depth'] = cnn_depth
    config.decoder['cnn_depth'] = cnn_depth
    
    # Fix state_dim and action_dim (they are -1 in config)
    config.state_dim = 9  # Based on the episode data
    config.action_dim = 7  # Based on the episode data
    config.num_actions = 7  # Same as action_dim
    
    # Fix numeric config values to ensure they are proper types
    config.opt_eps = float(config.opt_eps)
    config.model_lr = float(config.model_lr)
    config.grad_clip = float(config.grad_clip)
    config.dyn_min_std = float(config.dyn_min_std)
    config.unimix_ratio = float(config.unimix_ratio)
    config.discount = float(config.discount)
    config.weight_decay = float(config.weight_decay)
    config.kl_free = float(config.kl_free)
    config.dyn_scale = float(config.dyn_scale)
    config.rep_scale = float(config.rep_scale)
    
    # Fix nested numeric values
    config.critic["lr"] = float(config.critic["lr"])
    config.critic["eps"] = float(config.critic["eps"])
    config.critic["grad_clip"] = float(config.critic["grad_clip"])
    config.critic["outscale"] = float(config.critic["outscale"])
    config.critic["slow_target_fraction"] = float(config.critic["slow_target_fraction"])
    
    config.reward_head["outscale"] = float(config.reward_head["outscale"])
    config.cont_head["outscale"] = float(config.cont_head["outscale"])
    config.cont_head["loss_scale"] = float(config.cont_head["loss_scale"])
    config.decoder["outscale"] = float(config.decoder["outscale"])
    config.encoder["mlp_units"] = int(config.encoder["mlp_units"])
    config.decoder["mlp_units"] = int(config.decoder["mlp_units"])
    
    config.residual_actor["entropy"] = float(config.residual_actor["entropy"])
    config.residual_actor["unimix_ratio"] = float(config.residual_actor["unimix_ratio"])
    config.residual_actor["min_std"] = float(config.residual_actor["min_std"])
    config.residual_actor["max_std"] = float(config.residual_actor["max_std"])
    config.residual_actor["temp"] = float(config.residual_actor["temp"])
    config.residual_actor["lr"] = float(config.residual_actor["lr"])
    config.residual_actor["eps"] = float(config.residual_actor["eps"])
    config.residual_actor["grad_clip"] = float(config.residual_actor["grad_clip"])
    config.residual_actor["outscale"] = float(config.residual_actor["outscale"])
    
    config.dp["lr"] = float(config.dp["lr"])
    config.dp["train_steps"] = int(config.dp["train_steps"])
    config.dp["batch_size"] = int(config.dp["batch_size"])
    config.dp["max_iterations"] = int(config.dp["max_iterations"])
    config.dp["log_freq"] = int(config.dp["log_freq"])
    config.dp["eval_freq"] = int(config.dp["eval_freq"])
    config.dp["schedule_freq"] = int(config.dp["schedule_freq"])
    config.dp["devices"] = int(config.dp["devices"])
    config.dp["ac_chunk"] = int(config.dp["ac_chunk"])
    config.dp["img_chunk"] = int(config.dp["img_chunk"])
    config.dp["num_cams"] = int(config.dp["num_cams"])
    
    config.mppi["iterations"] = int(config.mppi["iterations"])
    config.mppi["num_elites"] = int(config.mppi["num_elites"])
    config.mppi["temperature"] = float(config.mppi["temperature"])
    config.mppi["num_samples"] = int(config.mppi["num_samples"])
    config.mppi["init_std"] = float(config.mppi["init_std"])
    config.mppi["abs_residual"] = float(config.mppi["abs_residual"])
    config.mppi["max_std"] = float(config.mppi["max_std"])
    config.mppi["min_std"] = float(config.mppi["min_std"])
    config.mppi["uncertainty_cost"] = float(config.mppi["uncertainty_cost"])
    config.mppi["action_l2_cost"] = float(config.mppi["action_l2_cost"])
    config.mppi["horizon"] = int(config.mppi["horizon"])
    config.mppi["discount"] = float(config.mppi["discount"])
    
    # Create observation space
    import gym
    obs_space = gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (config.state_dim,)),
        'agentview_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
        'robot0_eye_in_hand_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
        'is_first': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
        'is_last': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
        'is_terminal': gym.spaces.Box(0, 1, (1,), dtype=np.float32)
    })
    
    # Create base policy
    if config.state_only:
        encoder = None
    else:
        encoder = ResNetEncoder(num_cams=config.dp["num_cams"])
    
    preprocessor = Preprocessor(config=config)
    base_policy = DiffusionBasePolicy(
        preprocessor=preprocessor,
        encoder=encoder,
        config=config,
        device=config.device,
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        name="DP_Inference",
        logger=None,
    )
    
    # Load base policy checkpoint
    base_policy_path = Path(model_dir) / "latest_base_policy.pt"
    if base_policy_path.exists():
        base_policy.trainer.load_checkpoint(str(base_policy_path))
        print(f"✅ Loaded base policy from {base_policy_path}")
    else:
        raise FileNotFoundError(f"Base policy checkpoint not found at {base_policy_path}")
    
    # Load Dreamer model
    model = Dreamer(
        obs_space=obs_space,
        base_policy=base_policy,
        config=config,
        logger=None,
        dataset=None,
        expert_dataset=None,
    ).to(device)
    
    # Load Dreamer checkpoint
    dreamer_path = Path(model_dir) / "latest_residual_checkpoint.pt"
    if dreamer_path.exists():
        model.load_checkpoint(str(dreamer_path))
        print(f"✅ Loaded Dreamer checkpoint from {dreamer_path}")
    else:
        raise FileNotFoundError(f"Dreamer checkpoint not found at {dreamer_path}")
    
    model.eval()
    print(f"✅ Model loaded successfully")
    return model


def predict_action_sequence(model, episode, timestep, horizon=15):
    """Predict action sequence from a specific timestep using official SAILOR inference."""
    print(f"🎯 Predicting from timestep {timestep}...")
    
    # Get state and images at the specified timestep
    state = episode['state'][timestep].astype(np.float32)
    agentview_image = episode['agentview_image'][timestep].astype(np.uint8)
    robot0_eye_in_hand_image = episode['robot0_eye_in_hand_image'][timestep].astype(np.uint8)
    
    # Prepare observation as numpy arrays (like SAILOR expects)
    # Stack the data properly as the model expects
    obs = {
        'state': np.stack([state]),  # Add batch dimension
        'agentview_image': np.stack([agentview_image]),  # Add batch dimension
        'robot0_eye_in_hand_image': np.stack([robot0_eye_in_hand_image]),  # Add batch dimension
        'is_first': np.stack([np.array([1.0], dtype=np.float32)]),  # Add batch dimension
        'is_last': np.stack([np.array([0.0], dtype=np.float32)]),  # Add batch dimension
        'is_terminal': np.stack([np.array([0.0], dtype=np.float32)])  # Add batch dimension
    }
    
    # Predict action sequence using official SAILOR pattern
    with torch.no_grad():
        action_sequence = []
        state_var = None  # Initialize state
        
        for step in range(horizon):
            # Get action from model using official SAILOR get_action method
            action_dict, state_var = model.get_action(obs, state_var)
            
            # Compute action_sum from base_action and residual_action
            action_sum = model._task_behavior.get_action_sum(
                action_dict["base_action"], action_dict["residual_action"]
            )
            
            action_sequence.append(action_sum.cpu().numpy())
            
            # Update observation for next step
            obs['is_first'] = np.stack([np.array([0.0], dtype=np.float32)])
            if step == horizon - 1:
                obs['is_last'] = np.stack([np.array([1.0], dtype=np.float32)])
        
        return np.array(action_sequence).squeeze()


def main():
    # Fixed parameters
    episode_id = "demo_66"
    timesteps = [0, 50, 121]
    horizon = 8
    
    # Model directories to test
    model_dirs = ["models/256", "models/384", "models/512", "models/768"]
    
    print(f"🎯 Predicting action sequences for episode {episode_id}")
    print(f"📊 Timesteps: {timesteps}")
    print(f"⏱️  Horizon: {horizon}")
    print(f"🤖 Models: {list(model_dirs)}")
    
    # Load episode
    print(f"\n📂 Loading episode {episode_id}...")
    episodes_path = "wm_eval/episodes/can_episodes_50.pkl"
    
    with open(episodes_path, 'rb') as f:
        episodes = pickle.load(f)
    
    if episode_id not in episodes:
        print(f"❌ Episode {episode_id} not found!")
        return
    
    episode = episodes[episode_id]
    print(f"✅ Loaded episode with {len(episode['state'])} timesteps")
    
    # Check if timesteps are valid
    for t in timesteps:
        if t >= len(episode['state']):
            print(f"❌ Timestep {t} is out of range (max: {len(episode['state'])-1})")
            return
    
    # Predict for each model and timestep
    results = {}
    
    for model_dir in model_dirs:
        print(f"\n🔧 Predicting with {model_dir} model...")
        
        # Load model
        model = load_model(model_dir, "cuda:0")
        
        # Predict for each timestep
        model_results = {}
        for timestep in timesteps:
            print(f"  🎯 Timestep {timestep}...")
            action_sequence = predict_action_sequence(model, episode, timestep, horizon)
            
            model_results[f"timestep_{timestep}"] = {
                'action_sequence': action_sequence.tolist(),
                'shape': action_sequence.shape,
                'mean': float(np.mean(action_sequence)),
                'std': float(np.std(action_sequence))
            }
            
            print(f"    ✅ Shape: {action_sequence.shape}, Mean: {np.mean(action_sequence):.4f}, Std: {np.std(action_sequence):.4f}")
        
        results[model_dir] = model_results
    
    # Save results
    output_file = f"tts/predictions_{episode_id}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n🎉 Predictions complete!")
    print(f"📊 Results saved to: {output_file}")
    
    # Print summary
    print(f"\n📋 Summary:")
    for model_name, model_results in results.items():
        print(f"  {model_name}:")
        for timestep_name, timestep_results in model_results.items():
            print(f"    {timestep_name}: shape={timestep_results['shape']}, mean={timestep_results['mean']:.4f}")


if __name__ == "__main__":
    main() 