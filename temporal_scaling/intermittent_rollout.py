#!/usr/bin/env python3
"""
Intermittent Rollout Inference
Tests different resolution levels for reward/critic evaluation during MPPI planning.
Follows the same structure as simple_predict.py but with custom intermittent evaluation logic.
"""

import pickle
import numpy as np
import torch
import json
from pathlib import Path
import sys
import os
import yaml
import argparse
import types
from termcolor import cprint
import time
import imageio

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add sailor/diffusion to path for data4robotics import
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sailor", "diffusion"))

from sailor.dreamer.dreamer_class import Dreamer
from sailor.dreamer.imag_behavior import ImagBehavior
from sailor.policies.diffusion_base_policy import DiffusionBasePolicy
from sailor.classes.preprocess import Preprocessor
from sailor.classes.resnet_encoder import ResNetEncoder

# Add environment imports (like run_inference.py)
import sailor.dreamer.tools as tools
import environments.wrappers as wrappers

def make_env(config):
    """Create environment based on config - same as run_inference.py"""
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
        # Optional: recover env_meta from demo file if requested
        if getattr(config, 'use_demo_envmeta', False):
            try:
                from robomimic.utils.file_utils import get_env_metadata_from_dataset as get_meta
                from pathlib import Path
                demo_path = Path(config.datadir) / task / 'ph' / 'demo_v141.hdf5'
                if demo_path.exists():
                    env_meta = get_meta(dataset_path=str(demo_path))
                    print(f"[EnvSetup] recovered env_meta from demo: {demo_path}")
            except Exception as e:
                print(f"[EnvSetup] warning: failed to recover env_meta from demo ({e})")

        # Optional: force robot override
        force_robot = getattr(config, 'force_robot', None)
        if force_robot:
            try:
                env_meta.setdefault('env_kwargs', {})
                env_meta['env_kwargs']['robots'] = [force_robot]
                print(f"[EnvSetup] force_robot override applied: {force_robot}")
            except Exception as e:
                print(f"[EnvSetup] warning: failed to apply force_robot override ({e})")
        try:
            env_name = env_meta.get("env_name")
            robots = env_meta.get("env_kwargs", {}).get("robots")
        except Exception:
            env_name, robots = None, None
        print(f"[EnvSetup] suite={suite}, task={task}, dataset_path={dataset_path}")
        print(f"[EnvSetup] env_name={env_name}, robots={robots}")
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
        print(f"[EnvSetup] suite={suite}, task={task} (robocasa)")
        env = wrappers.TimeLimit(env, duration=config.time_limit)
        env = wrappers.SelectAction(env, key="action")
        env = wrappers.UUID(env)

    elif suite == "maniskill":
        from environments.maniskill.utils import make_maniskill_env

        env = make_maniskill_env(config, suite=suite, task=task)
        print(f"[EnvSetup] suite={suite}, task={task} (maniskill)")
        env = wrappers.UUID(env)

    else:
        raise ValueError(f"Unknown env suite {suite}")

    return env

# Resolution levels mapping to evaluation frequency
RESOLUTION_LEVELS = {
    'high': 1,      # every state
    'med-high': 2,  # every 2 states
    'med': 4,       # every 4 states
    'med-low': 6,   # every 6 states (essentially one state + final state)
    'low': float('inf')  # just final state
}


def load_config_from_checkpoint(config_path):
    """Load config from checkpoint directory - same as simple_predict.py"""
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


def intermittent_mppi_actions(self: ImagBehavior, latent, base_action):
    """Intermittent version of MPPI used during inference. Monkey-patched onto ImagBehavior."""

    resolution = getattr(self, "intermittent_resolution", "high")
    eval_freq = RESOLUTION_LEVELS[resolution]
    num_samples = self._config.mppi["num_samples"]
    horizon = self._config.mppi["horizon"]
    action_dim = self._config.num_actions

    _BS = latent["stoch"].shape[0]
    _state = {k: v.unsqueeze(1) for k, v in latent.items()}
    _state = {k: v.repeat(*[1 if i != 1 else num_samples for i in range(len(v.shape))]) for k, v in _state.items()}

    base_action = base_action.unsqueeze(1).expand(-1, num_samples, -1, -1)
    mean = torch.zeros(_BS, action_dim, horizon, device=self._config.device)
    std = torch.ones(_BS, action_dim, horizon, device=self._config.device) * self._config.mppi["init_std"]

    for _ in range(self._config.mppi["iterations"]):
        mppi_actions = (mean.unsqueeze(2) + std.unsqueeze(2) * torch.randn(_BS, action_dim, num_samples, horizon, device=self._config.device)).clamp(-self._config.mppi["abs_residual"], self._config.mppi["abs_residual"])
        input_data = {"post": _state, "obs_orig": {"base_action": base_action, "residual_action": mppi_actions.permute(0, 2, 1, 3)}}
        imag_feat, imag_state, imag_action = self._imagine(input_data, horizon, mode="residual_buffer")

        with torch.no_grad():
            if self._config.train_dp_mppi_params["use_discrim"]:
                if self._config.train_dp_mppi_params["discrim_state_only"]:
                    get_reward = lambda f, a: self._world_model.get_reward(f).mode()
                else:
                    get_reward = lambda f, a: self._world_model.get_reward(torch.cat([f, a], dim=-1)).mode()
            else:
                get_reward = lambda f, a: self._world_model.get_reward(f).mode()
            get_cont = lambda f: self._world_model.heads["cont"](f).mean

            G = 0
            discount = 1
            eval_calls = 0

            if resolution == 'low':
                for t in range(horizon - 1):
                    total_action = torch.clamp(imag_action["base_action"][t] + imag_action["residual_action"][t], -1, 1)
                    reward = torch.zeros_like(get_reward(imag_feat[t], total_action))
                    cont = torch.ones_like(get_cont(imag_feat[t]))
                    G += discount * reward
                    if self._config.mppi["action_l2_cost"] > 0:
                        act_norm = torch.norm(total_action, dim=-1)[:, None] / action_dim
                        G -= discount * self._config.mppi["action_l2_cost"] * act_norm
                    discount *= self._config.mppi["discount"] * cont

                total_action = torch.clamp(imag_action["base_action"][-1] + imag_action["residual_action"][-1], -1, 1)
                final_reward = get_reward(imag_feat[-1], total_action) * horizon
                eval_calls += 1
                final_value = G + discount * final_reward
                if self._config.mppi["uncertainty_cost"] > 0:
                    q_std = self.value.get_std(imag_feat[-1])
                    final_value -= discount * self._config.mppi["uncertainty_cost"] * q_std
                    eval_calls += 1
                final_value += discount * self.value(imag_feat[-1]).mode()
                eval_calls += 1
            else:
                prev_reward = None
                prev_cont = None
                for t in range(horizon - 1):
                    total_action = torch.clamp(imag_action["base_action"][t] + imag_action["residual_action"][t], -1, 1)
                    should_evaluate = (t % eval_freq == 0)
                    if should_evaluate:
                        reward = get_reward(imag_feat[t], total_action)
                        cont = get_cont(imag_feat[t])
                        eval_calls += 1
                        if self._config.mppi["uncertainty_cost"] > 0:
                            q_std = self.value.get_std(imag_feat[t])
                            G -= discount * self._config.mppi["uncertainty_cost"] * q_std
                            eval_calls += 1
                    else:
                        if prev_reward is not None:
                            reward = prev_reward
                            cont = prev_cont
                        else:
                            reward = get_reward(imag_feat[t], total_action)
                            cont = get_cont(imag_feat[t])
                            eval_calls += 1
                    prev_reward = reward
                    prev_cont = cont
                    G += discount * reward
                    if self._config.mppi["action_l2_cost"] > 0:
                        act_norm = torch.norm(total_action, dim=-1)[:, None] / action_dim
                        G -= discount * self._config.mppi["action_l2_cost"] * act_norm
                    discount *= self._config.mppi["discount"] * cont

                total_action = torch.clamp(imag_action["base_action"][-1] + imag_action["residual_action"][-1], -1, 1)
                final_reward = get_reward(imag_feat[-1], total_action)
                eval_calls += 1
                final_value = G + discount * final_reward
                if self._config.mppi["uncertainty_cost"] > 0:
                    q_std = self.value.get_std(imag_feat[-1])
                    final_value -= discount * self._config.mppi["uncertainty_cost"] * q_std
                    eval_calls += 1
                final_value += discount * self.value(imag_feat[-1]).mode()
                eval_calls += 1

        values = final_value.squeeze(-1).reshape(_BS, num_samples)
        elite_idxs = torch.topk(values, self._config.mppi["num_elites"], dim=1).indices
        elite_actions = torch.gather(
            mppi_actions.permute(0, 3, 2, 1),
            2,
            elite_idxs.unsqueeze(1).unsqueeze(-1).expand(-1, horizon, -1, action_dim),
        )
        elite_value = torch.gather(values, 1, elite_idxs)

        max_value = elite_value.max(1)[0]
        score = torch.exp(self._config.mppi["temperature"] * (elite_value - max_value.unsqueeze(1)))
        score /= score.sum(1, keepdim=True)
        score = score.unsqueeze(1).expand(-1, horizon, -1).unsqueeze(-1)
        mean = torch.sum(score * elite_actions, dim=2) / (score.sum(2, keepdim=True) + 1e-9).squeeze(-1)
        std = torch.sqrt(torch.sum(score * (elite_actions - mean.unsqueeze(2)) ** 2, dim=2) / (score.sum(2, keepdim=True) + 1e-9).squeeze(-1))
        std = std.clamp_(self._config.mppi["min_std"], self._config.mppi["max_std"])
        mean = mean.permute(0, 2, 1)
        std = std.permute(0, 2, 1)

    max_value_idx = values.argmax(dim=1)
    expanded_idx = max_value_idx.unsqueeze(1).unsqueeze(2).unsqueeze(3).expand(-1, mppi_actions.size(1), -1, mppi_actions.size(3))
    max_mppi_actions = torch.gather(mppi_actions, 2, expanded_idx).squeeze(2)
    self.last_eval_calls = int(eval_calls) if 'eval_calls' in locals() else 0

    return max_mppi_actions


def load_model(model_dir: str, device: str = "cuda:0"):
    """Load a complete SAILOR model - same structure as simple_predict.py"""
    print(f"🔄 Loading model from {model_dir}...")
    
    # Load config
    config_path = Path(model_dir) / "configs.yaml"
    config = load_config_from_checkpoint(config_path)
    config.device = device
    
    # Detect network size from model directory (same as simple_predict.py)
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
    else:
        network_size = 512  # default
        cnn_depth = 32
        dyn_discrete = 32
    
    print(f"Detected network size: {network_size} (CNN depth: {cnn_depth}, discrete: {dyn_discrete})")
    
    # Update config with detected parameters (same as simple_predict.py)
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
    
    # Fix numeric config values (same as simple_predict.py)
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
    
    # Fix nested numeric values (same as simple_predict.py)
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
    
    # Create observation space (same as simple_predict.py)
    import gym
    obs_space = gym.spaces.Dict({
        'state': gym.spaces.Box(-np.inf, np.inf, (config.state_dim,)),
        'agentview_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
        'robot0_eye_in_hand_image': gym.spaces.Box(0, 255, (config.image_size, config.image_size, 3), dtype=np.uint8),
        'is_first': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
        'is_last': gym.spaces.Box(0, 1, (1,), dtype=np.float32),
        'is_terminal': gym.spaces.Box(0, 1, (1,), dtype=np.float32)
    })
    
    # Create base policy (same as simple_predict.py)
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
    
    # Load base policy checkpoint (same as simple_predict.py)
    base_policy_path = Path(model_dir) / "latest_base_policy.pt"
    if base_policy_path.exists():
        base_policy.trainer.load_checkpoint(str(base_policy_path))
        print(f"✅ Loaded base policy from {base_policy_path}")
    else:
        raise FileNotFoundError(f"Base policy checkpoint not found at {base_policy_path}")
    
    # Load Dreamer model (same as simple_predict.py)
    model = Dreamer(
        obs_space=obs_space,
        base_policy=base_policy,
        config=config,
        logger=None,
        dataset=None,
        expert_dataset=None,
    ).to(device)
    
    # Load Dreamer checkpoint (same as simple_predict.py)
    dreamer_path = Path(model_dir) / "latest_residual_checkpoint.pt"
    if dreamer_path.exists():
        model.load_checkpoint(str(dreamer_path))
        print(f"✅ Loaded Dreamer checkpoint from {dreamer_path}")
    else:
        raise FileNotFoundError(f"Dreamer checkpoint not found at {dreamer_path}")
    
    model.eval()
    print(f"✅ Model loaded successfully")
    return model


def run_episodes_parallel(model, config, resolution='high', start_seed=0, num_episodes=5, save_video=False):
    """Run multiple episodes in parallel using ConcurrentEnvs (num_envs at a time)."""
    from environments.concurrent_envs import ConcurrentEnvs
    from sailor.policies.residual_policy import ResidualAgent

    # Monkey patch MPPI like single-episode path
    if hasattr(model._task_behavior, '_orig_mod'):
        original_mppi_actions = model._task_behavior._orig_mod.mppi_actions
        model._task_behavior._orig_mod.intermittent_resolution = resolution
        model._task_behavior._orig_mod.mppi_actions = types.MethodType(intermittent_mppi_actions, model._task_behavior._orig_mod)
    else:
        original_mppi_actions = model._task_behavior.mppi_actions
        model._task_behavior.intermittent_resolution = resolution
        model._task_behavior.mppi_actions = types.MethodType(intermittent_mppi_actions, model._task_behavior)

    results = []
    try:
        remaining = num_episodes
        global_ep_idx = 0
        while remaining > 0:
            batch_envs = min(getattr(config, 'num_envs', 1), remaining)
            # Seed deterministically for this batch
            tools.set_seed_everywhere(start_seed + global_ep_idx)

            envs = ConcurrentEnvs(config=config, env_make=make_env, num_envs=batch_envs)
            mppi_agent = ResidualAgent(agent=model, add_acts=True)

            obs = envs.reset()
            mppi_agent.reset()

            # Per-env trackers
            steps = np.zeros(batch_envs, dtype=np.int32)
            rewards = np.zeros(batch_envs, dtype=np.float32)
            successes = np.zeros(batch_envs, dtype=bool)
            done_flags = np.zeros(batch_envs, dtype=bool)
            eval_calls = np.zeros(batch_envs, dtype=np.int32)
            planning_steps = np.zeros(batch_envs, dtype=np.int32)

            # Video buffers per env
            frames = [[] for _ in range(batch_envs)] if save_video else None
            timestamp = time.strftime("%Y%m%d_%H%M%S") if save_video else None
            output_dir = Path(f"scratch_dir/temporal/{resolution}") if save_video else None
            if save_video:
                output_dir.mkdir(parents=True, exist_ok=True)
                # initial frames from obs
                if "agentview_image" in obs:
                    cam0 = obs.get("agentview_image")
                    cam1 = obs.get("robot0_eye_in_hand_image")
                    if isinstance(cam0, torch.Tensor):
                        cam0 = cam0.cpu().numpy()
                    if cam1 is not None and isinstance(cam1, torch.Tensor):
                        cam1 = cam1.cpu().numpy()
                    for i in range(batch_envs):
                        f0 = cam0[i]
                        if cam1 is not None:
                            try:
                                f0 = np.concatenate([cam0[i], cam1[i]], axis=1)
                            except Exception:
                                f0 = cam0[i]
                        frames[i].append(f0)

            # Rollout
            while (not np.all(done_flags)) and (np.max(steps) < config.time_limit):
                action_dict = mppi_agent.get_action(obs)
                planning_steps[~done_flags] += 1

                # Retrieve eval_calls from proper module (compiled or not)
                tb = model._task_behavior._orig_mod if hasattr(model._task_behavior, '_orig_mod') else model._task_behavior
                if hasattr(tb, 'last_eval_calls'):
                    eval_inc = int(getattr(tb, 'last_eval_calls', 0))
                    eval_calls[~done_flags] += eval_inc
                    tb.last_eval_calls = 0

                # Record frames from obs before stepping
                if save_video and "agentview_image" in obs:
                    cam0 = obs.get("agentview_image")
                    cam1 = obs.get("robot0_eye_in_hand_image")
                    if isinstance(cam0, torch.Tensor):
                        cam0 = cam0.cpu().numpy()
                    if cam1 is not None and isinstance(cam1, torch.Tensor):
                        cam1 = cam1.cpu().numpy()
                    for i in range(batch_envs):
                        if done_flags[i]:
                            continue
                        fi = cam0[i]
                        if cam1 is not None:
                            try:
                                fi = np.concatenate([cam0[i], cam1[i]], axis=1)
                            except Exception:
                                fi = cam0[i]
                        frames[i].append(fi)

                # Build action array
                if isinstance(action_dict, dict):
                    if "base_action" in action_dict and "residual_action" in action_dict:
                        action = np.clip(action_dict["base_action"] + action_dict["residual_action"], -1, 1)
                    else:
                        # get first value, ensure shape (E, A)
                        first = action_dict.get("action", list(action_dict.values())[0])
                        action = np.clip(first, -1, 1)
                else:
                    action = np.clip(action_dict, -1, 1)

                obs, reward, done, info = envs.step(action)

                # Update trackers
                for i in range(batch_envs):
                    if done_flags[i]:
                        continue
                    rewards[i] += float(reward[i])
                    steps[i] += 1
                    if bool(info["success"][i]):
                        successes[i] = True
                    if bool(done[i]):
                        done_flags[i] = True

            # Save per-env results and videos
            for i in range(batch_envs):
                if save_video and len(frames[i]) > 0:
                    try:
                        status = 'succ' if successes[i] else 'fail'
                        ext = 'gif' if getattr(config, 'video_format', 'mp4') == 'gif' else 'mp4'
                        video_filename = f"{resolution}_episode_{global_ep_idx + i}_{status}_{timestamp}.{ext}"
                        video_path = output_dir / video_filename
                        fa = np.array(frames[i])
                        if len(fa.shape) == 5:
                            fa = fa.squeeze(1)
                        elif len(fa.shape) != 4:
                            cprint(f"Warning: Unexpected frame shape {fa.shape}, skipping video save", "yellow")
                        fa = np.clip(fa, 0, 255).astype(np.uint8)
                        if ext == 'gif':
                            imageio.mimsave(str(video_path), fa, fps=30)
                        else:
                            imageio.mimwrite(str(video_path), fa, fps=30, codec="libx264", format="mp4", quality=10)
                    except Exception as e:
                        cprint(f"Warning: Could not save video for env {i}: {e}", "yellow")

                results.append({
                    'steps': int(steps[i]),
                    'reward': float(rewards[i]),
                    'success': bool(successes[i]),
                    'eval_calls': int(eval_calls[i]),
                    'planning_steps': int(planning_steps[i])
                })

            global_ep_idx += batch_envs
            remaining -= batch_envs

        return results
    finally:
        # Restore original MPPI method
        if hasattr(model._task_behavior, '_orig_mod'):
            model._task_behavior._orig_mod.mppi_actions = original_mppi_actions
        else:
            model._task_behavior.mppi_actions = original_mppi_actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='robomimic__can', help='Task name')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model directory')
    parser.add_argument('--resolution', type=str, choices=list(RESOLUTION_LEVELS.keys()), 
                       help='Single resolution to test')
    parser.add_argument('--resolutions', type=str, 
                       help='Comma-separated list of resolutions to test')
    parser.add_argument('--num_episodes', type=int, default=5, help='Number of episodes to test')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--output', type=str, help='Output JSON file for results')
    parser.add_argument('--save_video', action='store_true', help='Save video recordings of episodes')
    parser.add_argument('--video_format', type=str, choices=['mp4', 'gif'], default='mp4', help='Video format to save (mp4 or gif)')
    parser.add_argument('--use_demo_envmeta', action='store_true', help='Recover env meta (env_name, robots, etc.) from demo_v141.hdf5')
    parser.add_argument('--force_robot', type=str, help='Override robot model used by the environment (e.g., Panda)')
    
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model_path, args.device)
    
    # Set task in config
    model._config.task = args.task
    # Propagate video format into config for downstream use
    model._config.video_format = args.video_format
    
    # Add missing config attributes needed for environment creation
    if not hasattr(model._config, 'shape_rewards'):
        model._config.shape_rewards = True
    if not hasattr(model._config, 'image_size'):
        model._config.image_size = 64
    if not hasattr(model._config, 'done_mode'):
        model._config.done_mode = 1
    if not hasattr(model._config, 'time_limit') or model._config.time_limit == -1:
        model._config.time_limit = 200
    if not hasattr(model._config, 'datadir') or model._config.datadir is None:
        model._config.datadir = "datasets/robomimic_datasets"
    if not hasattr(model._config, 'action_repeat'):
        model._config.action_repeat = 1
    
    # Determine resolutions to test
    if args.resolution:
        resolutions = [args.resolution]
    elif args.resolutions:
        resolutions = [x.strip() for x in args.resolutions.split(",")]
    else:
        resolutions = ['high']  # default

    print(f"\n🎯 Testing resolutions: {resolutions}")
    print(f"📊 Episodes: {args.num_episodes}")

    results = {}

    for resolution in resolutions:
        cprint(f"\n🔄 Testing resolution: {resolution}", "cyan")
        # Run in parallel batches using configured num_envs
        _t0 = time.time()
        batch_results = run_episodes_parallel(
            model=model,
            config=model._config,
            resolution=resolution,
            start_seed=0,
            num_episodes=args.num_episodes,
            save_video=args.save_video,
        )
        elapsed = time.time() - _t0

        # Print per-episode
        for idx, epres in enumerate(batch_results):
            cprint(f"    Ep {idx+1}: Steps: {epres['steps']}, Eval Calls: {epres['eval_calls']}, Reward: {epres['reward']:.2f}, Success: {epres['success']}", "white")

        # Aggregate results
        total_steps = sum(r['steps'] for r in batch_results)
        total_eval_calls = sum(r['eval_calls'] for r in batch_results)
        avg_reward = float(np.mean([r['reward'] for r in batch_results])) if batch_results else 0.0
        success_rate = float(np.mean([r['success'] for r in batch_results])) if batch_results else 0.0
        total_planning_steps = sum(r['planning_steps'] for r in batch_results)
        efficiency = total_planning_steps / total_eval_calls if total_eval_calls > 0 else 0
        steps_per_sec = total_steps / elapsed if elapsed > 0 else 0

        results[resolution] = {
            'episodes': batch_results,
            'summary': {
                'total_steps': total_steps,
                'total_eval_calls': total_eval_calls,
                'total_planning_steps': total_planning_steps,
                'avg_reward': float(avg_reward),
                'success_rate': float(success_rate),
                'efficiency': float(efficiency),
                'elapsed_sec': float(elapsed),
                'steps_per_sec': float(steps_per_sec),
            }
        }

        cprint(f"  ⏱ Time: {elapsed:.2f}s, Steps/s: {steps_per_sec:.1f}", "cyan")
        cprint(f"  📈 Summary - Avg Reward: {avg_reward:.2f}, Success Rate: {success_rate:.2%}, Efficiency: {efficiency:.2f}", "green")

    # Save results if output file specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to {args.output}")

    print("\n✅ Intermittent rollout evaluation complete!")


if __name__ == "__main__":
    main()