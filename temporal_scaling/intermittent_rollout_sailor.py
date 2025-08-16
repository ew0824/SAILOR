#!/usr/bin/env python3
"""
Adapted Intermittent Rollout with SAILOR Evaluation Structure
Combines temporal scaling from intermittent_rollout.py with robust evaluation from sailor_evaluation.py
"""

import argparse
import time
import torch
import numpy as np
import os
import pathlib
import sys
import json
from termcolor import cprint

# Add the parent directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "sailor/diffusion"))

import sailor.dreamer.tools as tools
from sailor.classes.preprocess import Preprocessor
from sailor.classes.resnet_encoder import ResNetEncoder
from sailor.policies.diffusion_base_policy import DiffusionBasePolicy
from sailor.dreamer.dreamer_class import Dreamer
from environments.concurrent_envs import ConcurrentEnvs
import environments.wrappers as wrappers
from sailor.classes.evaluator import ModelEvaluator
from sailor.policies.residual_policy import ResidualAgent


# Resolution levels mapping to evaluation frequency
RESOLUTION_LEVELS = {
    'high': 1,      # every state
    'med-high': 2,  # every 2 states
    'med': 4,       # every 4 states
    'med-low': 6,   # every 6 states (essentially one state + final state)
    'low': float('inf')  # just final state
}


def make_env(config):
    """Create environment based on config - from sailor_evaluation.py"""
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

    else:
        raise ValueError(f"Unknown env suite {suite}")

    return env


def load_config_from_checkpoint(config_path):
    """Load configuration from checkpoint directory - from sailor_evaluation.py"""
    import ruamel.yaml as yaml
    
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


def intermittent_mppi_actions(self, latent, base_action):
    """Intermittent version of MPPI used during inference. Monkey-patched onto ImagBehavior."""

    # Debug print to verify function is called
    # print(f"🎯 INTERMITTENT MPPI CALLED! Resolution: {getattr(self, 'intermittent_resolution', 'unknown')}")
    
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
    
    # Debug output to verify eval_calls tracking
    print(f"🎯 INTERMITTENT MPPI COMPLETED! Resolution: {resolution}, Eval calls: {eval_calls}, Stored in last_eval_calls: {self.last_eval_calls}")

    return max_mppi_actions


def evaluate_intermittent_mppi(config, model_path, resolution='high', eval_num_runs=50):
    """Evaluate intermittent MPPI policy using SAILOR's evaluation methodology"""
    cprint(f"=== Evaluating Intermittent MPPI Policy (Resolution: {resolution}) ===", "cyan", attrs=["bold"])
    
    # Create environments
    suite, task = config.task.split("__", 1)
    if suite in ["robomimic", "robocasa"]:
        envs = ConcurrentEnvs(
            config=config, env_make=make_env, num_envs=config.num_envs
        )
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    
    # Load base policy
    cprint("Loading base diffusion policy...", "cyan")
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
        name="DP_Intermittent",
        logger=None,
    )
    
    # Load base policy checkpoint
    base_policy_path = pathlib.Path(model_path) / "latest_base_policy.pt"
    if base_policy_path.exists():
        base_policy.trainer.load_checkpoint(str(base_policy_path))
        cprint(f"Loaded base policy from {base_policy_path}", "green")
    else:
        raise FileNotFoundError(f"Base policy checkpoint not found at {base_policy_path}")
    
    # Load Dreamer model
    cprint("Loading Dreamer model...", "cyan")
    dreamer_class = Dreamer(
        obs_space=envs.observation_space,
        base_policy=base_policy,
        config=config,
        logger=None,
        dataset=None,
        expert_dataset=None,
    ).to(config.device)
    
    # Load Dreamer checkpoint
    dreamer_path = pathlib.Path(model_path) / "latest_residual_checkpoint.pt"
    if dreamer_path.exists():
        dreamer_class.load_checkpoint(str(dreamer_path))
        cprint(f"Loaded Dreamer checkpoint from {dreamer_path}", "green")
    else:
        raise FileNotFoundError(f"Dreamer checkpoint not found at {dreamer_path}")
    
    # Create residual agent with resolution setting
    residual_agent = ResidualAgent(
        agent=dreamer_class,
        add_acts=True,
    )
    
    # Patch the ImagBehavior instance with intermittent MPPI (after compilation)
    import types
    # Store original method and patch the instance - handle compiled case
    if hasattr(residual_agent.agent._task_behavior, '_orig_mod'):
        original_mppi_actions = residual_agent.agent._task_behavior._orig_mod.mppi_actions
        residual_agent.agent._task_behavior._orig_mod.intermittent_resolution = resolution
        residual_agent.agent._task_behavior._orig_mod.mppi_actions = types.MethodType(intermittent_mppi_actions, residual_agent.agent._task_behavior._orig_mod)
    else:
        original_mppi_actions = residual_agent.agent._task_behavior.mppi_actions
        residual_agent.agent._task_behavior.intermittent_resolution = resolution
        residual_agent.agent._task_behavior.mppi_actions = types.MethodType(intermittent_mppi_actions, residual_agent.agent._task_behavior)
    cprint(f"Successfully patched mppi_actions method for resolution: {resolution}", "green")
    
    # Verify the patching worked
    print(f"🔍 VERIFICATION: mppi_actions function name: {residual_agent.agent._task_behavior.mppi_actions.__name__}")
    print(f"🔍 VERIFICATION: mppi_actions function module: {residual_agent.agent._task_behavior.mppi_actions.__module__}")
    
    # Set resolution for the agent - this will be used by the patched ImagBehavior
    residual_agent.intermittent_resolution = resolution
    cprint(f"Set intermittent resolution to: {resolution}", "cyan")
    
    # Create evaluator
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = pathlib.Path(f"temporal_scaling/int_rollout_results/{config.task}/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator = ModelEvaluator(
        agent=residual_agent,
        envs=envs,
        default_seed=config.seed,
        parent_output_dir=output_dir / "videos",
        step=f"resolution_{resolution}",
        eval_num_runs=eval_num_runs,
        visualize=config.visualize_eval,
    )
    
    # Debug: Check if the agent in evaluator still has our patched method
    print(f"🔍 EVALUATOR AGENT CHECK: mppi_actions function name: {evaluator.agent.agent._task_behavior.mppi_actions.__name__}")
    print(f"🔍 EVALUATOR AGENT CHECK: mppi_actions function module: {evaluator.agent.agent._task_behavior.mppi_actions.__module__}")
    
    # Run evaluation
    cprint(f"Starting evaluation with resolution: {resolution}", "cyan")
    start_time = time.time()
    try:
        (
            avg_success_rate,
            avg_total_avg_reward,
            episode_length,
            avg_total_orig_reward,
        ) = evaluator.evaluate_agent()
        cprint(f"Evaluation completed successfully", "green")
        
        # Get eval_calls information from the agent
        total_eval_calls = 0
        if hasattr(residual_agent, 'agent') and hasattr(residual_agent.agent, '_task_behavior'):
            tb = residual_agent.agent._task_behavior._orig_mod if hasattr(residual_agent.agent._task_behavior, '_orig_mod') else residual_agent.agent._task_behavior
            if hasattr(tb, 'last_eval_calls'):
                total_eval_calls = getattr(tb, 'last_eval_calls', 0)
                cprint(f"Total eval calls for resolution {resolution}: {total_eval_calls}", "cyan")
        
    except Exception as e:
        cprint(f"Error during evaluation: {str(e)}", "red")
        cprint(f"Error type: {type(e).__name__}", "red")
        import traceback
        cprint(f"Traceback: {traceback.format_exc()}", "red")
        raise
    end_time = time.time()
    
    # Save results
    results = {
        "resolution": resolution,
        "success_rate": avg_success_rate,
        "avg_reward": avg_total_avg_reward,
        "episode_length": episode_length,
        "avg_orig_reward": avg_total_orig_reward,
        "eval_num_runs": eval_num_runs,
        "time_taken": end_time - start_time,
        "model_path": str(model_path),
        "task": config.task,
        "total_eval_calls": total_eval_calls,
    }
    
    results_file = output_dir / f"results_resolution_{resolution}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    cprint(f"\nIntermittent MPPI Policy Results (Resolution: {resolution}):", "yellow", attrs=["bold"])
    cprint(f"  Success Rate: {avg_success_rate:.2%}", "cyan")
    cprint(f"  Average Reward: {avg_total_avg_reward:.2f}", "cyan")
    cprint(f"  Episode Length: {episode_length:.2f}", "cyan")
    cprint(f"  Total Eval Calls: {total_eval_calls}", "cyan")
    cprint(f"  Time taken: {end_time - start_time:.2f} seconds", "cyan")
    cprint(f"  Results saved to: {results_file}", "cyan")
    
    return avg_success_rate, avg_total_avg_reward, episode_length


def main():
    parser = argparse.ArgumentParser(description="Intermittent Rollout with SAILOR Evaluation Structure")
    parser.add_argument("--task", type=str, required=False, default="robomimic__can", help="Task name")
    parser.add_argument("--model_path", type=str, required=False, default="models/512", help="Path to trained model directory")
    parser.add_argument("--resolution", type=str, default="high", choices=["high", "med-high", "med", "med-low", "low"], help="Temporal resolution level")
    parser.add_argument("--eval_num_runs", type=int, default=50, help="Number of evaluation runs")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    
    args = parser.parse_args()
    
    # Load configuration from checkpoint
    config_path = os.path.join(args.model_path, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    
    config = load_config_from_checkpoint(config_path)
    config.device = args.device
    
    # Set state_dim and action_dim for robomimic can task
    if config.task == "robomimic__can":
        config.state_dim = 9
        config.action_dim = 7
        config.num_actions = 7
    
    # Debug: Check compile setting
    print(f"🔍 CONFIG CHECK: compile setting: {getattr(config, 'compile', 'NOT_SET')}")
    print(f"🔍 CONFIG CHECK: compile type: {type(getattr(config, 'compile', 'NOT_SET'))}")
    
    # Disable compilation to allow our patching to work
    
    # Disable compilation to allow our patching to work
    config.compile = True
    print(f"🔍 CONFIG CHECK: compile setting after override: {config.compile}")
    
    cprint("Intermittent Rollout Evaluation", "cyan", attrs=["bold"])
    cprint(f"Task: {config.task}", "cyan")
    cprint(f"Model Path: {args.model_path}", "cyan")
    cprint(f"Resolution: {args.resolution}", "cyan")
    cprint(f"Device: {args.device}", "cyan")
    cprint(f"Eval Num Runs: {args.eval_num_runs}", "cyan")
    cprint(f"Num Envs: {config.num_envs}", "cyan")
    
    # Run evaluation
    success_rate, avg_reward, episode_length = evaluate_intermittent_mppi(
        config=config,
        model_path=args.model_path,
        resolution=args.resolution,
        eval_num_runs=args.eval_num_runs
    )
    
    cprint(f"\nEvaluation completed!", "green", attrs=["bold"])
    cprint(f"Resolution {args.resolution} - Success Rate: {success_rate:.2%}", "green")


if __name__ == "__main__":
    main()
