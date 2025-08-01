#!/usr/bin/env python3
"""
Oracle Evaluation Script for SAILOR Action Sequences

This script evaluates predicted action sequences using a "better" model's world model
as an oracle to simulate the trajectories and assess their quality.
"""

import json
import numpy as np
import torch
import yaml
from pathlib import Path
import sys
import os

# Add SAILOR diffusion path for data4robotics import
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sailor", "diffusion"))

from sailor.dreamer.dreamer_class import Dreamer
from sailor.dreamer.wm import WorldModel
from sailor.classes.preprocess import Preprocessor
from sailor.classes.resnet_encoder import ResNetEncoder
from sailor.policies.diffusion_base_policy import DiffusionBasePolicy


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


def load_oracle_world_model(model_dir: str, device: str = "cuda:0"):
    """Load only the World Model part of a SAILOR model for oracle evaluation."""
    print(f"🔄 Loading oracle world model from {model_dir}...")
    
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
    elif "768" in model_name:
        network_size = 768
        cnn_depth = 48
        dyn_discrete = 48
    else:
        network_size = 256
        cnn_depth = 16
        dyn_discrete = 16
    
    print(f"Oracle model size: {network_size} (CNN depth: {cnn_depth}, discrete: {dyn_discrete})")
    
    # Update config with detected parameters
    config.dyn_deter = network_size
    config.dyn_hidden = network_size
    config.dyn_discrete = dyn_discrete
    config.units = network_size
    config.encoder['cnn_depth'] = cnn_depth
    config.decoder['cnn_depth'] = cnn_depth
    
    # Fix state_dim and action_dim
    config.state_dim = 9
    config.action_dim = 7
    config.num_actions = 7
    
    # Fix numeric config values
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
    
    # Create a dummy base policy (we don't need it for evaluation)
    preprocessor = Preprocessor(config=config)
    encoder = ResNetEncoder(num_cams=config.dp["num_cams"]) if not config.state_only else None
    base_policy = DiffusionBasePolicy(
        preprocessor=preprocessor,
        encoder=encoder,
        config=config,
        device=config.device,
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        name="DP_Dummy",
        logger=None,
    )
    
    # Create Dreamer model (this contains the World Model)
    model = Dreamer(
        obs_space=obs_space,
        base_policy=base_policy,
        config=config,
        logger=None,
        dataset=None,
        expert_dataset=None,
    ).to(device)
    
    # Load Dreamer checkpoint (this contains the World Model)
    dreamer_path = Path(model_dir) / "latest_residual_checkpoint.pt"
    if dreamer_path.exists():
        model.load_checkpoint(str(dreamer_path))
        print(f"✅ Loaded oracle world model from {dreamer_path}")
    else:
        raise FileNotFoundError(f"Dreamer checkpoint not found at {dreamer_path}")
    
    model.eval()
    print(f"✅ Oracle world model loaded successfully")
    return model


def evaluate_action_sequence(world_model, episode, timestep, action_sequence):
    """Evaluate an action sequence using the oracle world model."""
    print(f"🔍 Evaluating action sequence from timestep {timestep}...")
    
    # Get initial state and images
    initial_state = episode['state'][timestep].astype(np.float32)
    initial_agentview = episode['agentview_image'][timestep].astype(np.uint8)
    initial_eye_in_hand = episode['robot0_eye_in_hand_image'][timestep].astype(np.uint8)
    
    # Prepare initial observation
    initial_obs = {
        'state': np.stack([initial_state]),
        'agentview_image': np.stack([initial_agentview]),
        'robot0_eye_in_hand_image': np.stack([initial_eye_in_hand]),
        'is_first': np.stack([np.array([1.0], dtype=np.float32)]),
        'is_last': np.stack([np.array([0.0], dtype=np.float32)]),
        'is_terminal': np.stack([np.array([0.0], dtype=np.float32)])
    }
    
    # Simulate the action sequence through the world model
    with torch.no_grad():
        # Initialize state
        state_var = None
        current_obs = initial_obs.copy()
        
        # Track trajectory
        trajectory = {
            'states': [initial_state],
            'rewards': [],
            'latents': [],
            'features': []
        }
        
        total_reward = 0.0
        
        for i, action in enumerate(action_sequence):
            # Convert action to tensor with correct dtype
            action_tensor = torch.tensor(action, device=world_model._config.device, dtype=torch.float32).unsqueeze(0)
            
            # Get next state using world model dynamics
            # First encode current observation
            obs_dreamer = {k: np.expand_dims(v, axis=1) for k, v in current_obs.items()}
            obs_dreamer = world_model._wm.preprocess(obs_dreamer)
            embed = world_model._wm.encoder(obs_dreamer)
            embed = embed.squeeze(1)
            
            # Step through dynamics
            if state_var is None:
                latent = action = None
            else:
                latent, action = state_var
            
            # Convert is_first to tensor
            is_first_tensor = torch.tensor(current_obs["is_first"], device=world_model._config.device)
            
            latent, _ = world_model._wm.dynamics.obs_step(
                latent, action_tensor, embed, is_first_tensor
            )
            
            # Get features and reward
            feat = world_model._wm.dynamics.get_feat(latent)
            reward = world_model._wm.get_reward(feat).mode()
            
            # Update state
            state_var = (latent, action_tensor)
            
            # Store trajectory info
            trajectory['states'].append(feat.cpu().numpy().squeeze())
            trajectory['rewards'].append(reward.cpu().numpy().squeeze())
            trajectory['latents'].append({k: v.cpu().numpy().squeeze() for k, v in latent.items()})
            trajectory['features'].append(feat.cpu().numpy().squeeze())
            
            total_reward += reward.cpu().numpy().squeeze()
            
            # Update observation for next step (simplified - in reality we'd need to decode images)
            current_obs['is_first'] = np.stack([np.array([0.0], dtype=np.float32)])
            if i == len(action_sequence) - 1:
                current_obs['is_last'] = np.stack([np.array([1.0], dtype=np.float32)])
        
        # Calculate evaluation metrics
        evaluation = {
            'total_reward': float(total_reward),
            'mean_reward': float(np.mean(trajectory['rewards'])),
            'std_reward': float(np.std(trajectory['rewards'])),
            'final_reward': float(trajectory['rewards'][-1]) if trajectory['rewards'] else 0.0,
            'trajectory_length': len(action_sequence),
            'action_sequence_mean': float(np.mean(action_sequence)),
            'action_sequence_std': float(np.std(action_sequence)),
            'action_sequence_norm': float(np.linalg.norm(action_sequence, axis=1).mean())
        }
        
        print(f"    📊 Total Reward: {evaluation['total_reward']:.4f}")
        print(f"    📊 Mean Reward: {evaluation['mean_reward']:.4f}")
        print(f"    📊 Final Reward: {evaluation['final_reward']:.4f}")
        
        return evaluation, trajectory


def main():
    """Main evaluation function."""
    # Configuration
    episode_id = "demo_66"
    timesteps = [0, 50, 121]
    oracle_model_dir = "models/768"  # Use 384 as oracle (better than 256)
    
    # Load predictions
    predictions_path = f"tts/predictions_{episode_id}.json"
    if not Path(predictions_path).exists():
        print(f"❌ Predictions file not found: {predictions_path}")
        print("Please run simple_predict.py first to generate predictions.")
        return
    
    with open(predictions_path, 'r') as f:
        predictions = json.load(f)
    
    # Load episode
    episodes_path = "wm_eval/episodes/can_episodes_50.pkl"
    if not Path(episodes_path).exists():
        print(f"❌ Episode file not found: {episodes_path}")
        return
    
    import pickle
    with open(episodes_path, 'rb') as f:
        episodes = pickle.load(f)
    
    episode = episodes[episode_id]
    print(f"✅ Loaded episode {episode_id} with {len(episode['state'])} timesteps")
    
    # Load oracle world model
    oracle_model = load_oracle_world_model(oracle_model_dir)
    
    # Evaluate each prediction
    results = {}
    
    for model_name, model_predictions in predictions.items():
        print(f"\n🔍 Evaluating predictions from {model_name}...")
        results[model_name] = {}
        
        for timestep_key, prediction_data in model_predictions.items():
            timestep = int(timestep_key.split('_')[1])
            action_sequence = np.array(prediction_data['action_sequence'])
            
            print(f"  🎯 Timestep {timestep}...")
            evaluation, trajectory = evaluate_action_sequence(
                oracle_model, episode, timestep, action_sequence
            )
            
            results[model_name][timestep_key] = {
                'evaluation': evaluation,
                'trajectory': trajectory
            }
    
    # Save results
    output_path = f"tts/oracle_evaluation_{episode_id}.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n🎉 Oracle evaluation complete!")
    print(f"📊 Results saved to: {output_path}")
    
    # Print summary
    print(f"\n📋 Oracle Evaluation Summary:")
    for model_name, model_results in results.items():
        print(f"  {model_name}:")
        for timestep_key, result in model_results.items():
            eval_data = result['evaluation']
            print(f"    {timestep_key}: Total Reward = {eval_data['total_reward']:.4f}")


if __name__ == "__main__":
    main() 