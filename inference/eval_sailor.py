#!/usr/bin/env python3
"""
SAILOR Evaluation Script - Matches SAILOR's evaluation methodology exactly

This script replicates the exact evaluation process used by SAILOR during training.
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
from sailor.policies.residual_policy import ResidualAgent
from sailor.classes.evaluator import ModelEvaluator
from environments.concurrent_envs import ConcurrentEnvs
import environments.wrappers as wrappers


def make_env(config):
    """Create environment based on config - same as SAILOR"""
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


def load_config_from_checkpoint(config_path):
    """Load configuration from checkpoint directory"""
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


def evaluate_base_policy(config, model_path, eval_num_runs=50):
    """Evaluate base diffusion policy using SAILOR's exact methodology"""
    cprint("=== Evaluating Base Diffusion Policy ===", "yellow", attrs=["bold"])
    
    # Create environments exactly like SAILOR does
    suite, task = config.task.split("__", 1)
    if suite in ["robomimic", "robocasa"]:
        envs = ConcurrentEnvs(
            config=config, env_make=make_env, num_envs=config.num_envs
        )
    else:
        raise ValueError(f"Unsupported suite: {suite}")
    
    # Load base policy exactly like SAILOR does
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
        name="DP_Eval",
        logger=None,
    )
    
    # Load checkpoint
    ckpt_path = pathlib.Path(model_path) / "latest_base_policy.pt"
    if ckpt_path.exists():
        base_policy.trainer.load_checkpoint(str(ckpt_path))
        cprint(f"Loaded base policy from {ckpt_path}", "green")
    else:
        raise FileNotFoundError(f"Base policy checkpoint not found at {ckpt_path}")
    
    # Evaluate using SAILOR's ModelEvaluator
    evaluator = ModelEvaluator(
        agent=base_policy,
        envs=envs,
        default_seed=config.seed,
        parent_output_dir=pathlib.Path(f"inference/sailor_eval_results/{config.task}/base_policy"),
        eval_num_runs=eval_num_runs,
        visualize=config.visualize_eval,
    )
    
    avg_success_rate, avg_total_avg_reward, episode_length, avg_total_orig_reward = evaluator.evaluate_agent()
    
    cprint(f"\nBase Policy Results:", "green")
    cprint(f"  Success Rate: {avg_success_rate:.2%}", "green")
    cprint(f"  Average Reward: {avg_total_avg_reward:.2f}", "green")
    cprint(f"  Episode Length: {episode_length:.2f}", "green")
    
    return avg_success_rate, avg_total_avg_reward, episode_length


def evaluate_mppi_policy(config, model_path, eval_num_runs=50):
    """Evaluate MPPI policy using SAILOR's exact methodology"""
    cprint("=== Evaluating MPPI Policy ===", "yellow", attrs=["bold"])
    
    # Create environments exactly like SAILOR does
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
        name="DP_Eval",
        logger=None,
    )
    
    # Load checkpoint
    ckpt_path = pathlib.Path(model_path) / "latest_base_policy.pt"
    if ckpt_path.exists():
        base_policy.trainer.load_checkpoint(str(ckpt_path))
        cprint(f"Loaded base policy from {ckpt_path}", "green")
    else:
        raise FileNotFoundError(f"Base policy checkpoint not found at {ckpt_path}")
    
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
    
    # Load checkpoint
    ckpt_path = pathlib.Path(model_path) / "latest_residual_checkpoint.pt"
    if ckpt_path.exists():
        dreamer_class.load_checkpoint(str(ckpt_path))
        cprint(f"Loaded Dreamer checkpoint from {ckpt_path}", "green")
    else:
        cprint("Warning: Dreamer checkpoint not found, using untrained world model", "yellow")
    
    # Create ResidualAgent exactly like SAILOR does
    residual_agent = ResidualAgent(
        agent=dreamer_class,
        add_acts=True,
    )
    
    # Evaluate using SAILOR's ModelEvaluator
    evaluator = ModelEvaluator(
        agent=residual_agent,
        envs=envs,
        default_seed=config.seed,
        parent_output_dir=pathlib.Path(f"inference/sailor_eval_results/{config.task}/mppi_policy"),
        eval_num_runs=eval_num_runs,
        visualize=config.visualize_eval,
    )
    
    avg_success_rate, avg_total_avg_reward, episode_length, avg_total_orig_reward = evaluator.evaluate_agent()
    
    cprint(f"\nMPPI Policy Results:", "green")
    cprint(f"  Success Rate: {avg_success_rate:.2%}", "green")
    cprint(f"  Average Reward: {avg_total_avg_reward:.2f}", "green")
    cprint(f"  Episode Length: {episode_length:.2f}", "green")
    
    return avg_success_rate, avg_total_avg_reward, episode_length


def main():
    parser = argparse.ArgumentParser(description="SAILOR Evaluation - Exact Methodology")
    parser.add_argument("--task", type=str, required=False, default="robomimic__can", help="Task name")
    parser.add_argument("--model_path", type=str, required=False, default="scratch_dir/logs/robomimic__can/seed42_demos5/seed42", help="Path to trained model directory")
    parser.add_argument("--mode", type=str, default="both", choices=["base", "mppi", "both"], help="Evaluation mode")
    parser.add_argument("--eval_num_runs", type=int, default=50, help="Number of evaluation runs (default: 50 like SAILOR)")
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
    
    cprint("SAILOR Evaluation", "cyan", attrs=["bold"])
    cprint(f"Task: {config.task}", "cyan")
    cprint(f"Model Path: {args.model_path}", "cyan")
    cprint(f"Mode: {args.mode.upper()}", "cyan")
    cprint(f"Device: {args.device}", "cyan")
    cprint(f"Eval Num Runs: {args.eval_num_runs}", "cyan")
    cprint(f"Num Envs: {config.num_envs}", "cyan")
    
    results = {}
    
    if args.mode in ["base", "both"]:
        base_sr, base_reward, base_length = evaluate_base_policy(config, args.model_path, args.eval_num_runs)
        results["base_policy"] = {
            "success_rate": base_sr,
            "avg_reward": base_reward,
            "episode_length": base_length
        }
    
    if args.mode in ["mppi", "both"]:
        mppi_sr, mppi_reward, mppi_length = evaluate_mppi_policy(config, args.model_path, args.eval_num_runs)
        results["mppi_policy"] = {
            "success_rate": mppi_sr,
            "avg_reward": mppi_reward,
            "episode_length": mppi_length
        }
    
    # Save results
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = pathlib.Path(f"inference/sailor_eval_results/{config.task}/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results["metadata"] = {
        "task": config.task,
        "model_path": args.model_path,
        "mode": args.mode,
        "eval_num_runs": args.eval_num_runs,
        "device": args.device,
        "timestamp": timestamp
    }
    
    with open(output_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    cprint(f"\nEvaluation completed!", "green", attrs=["bold"])
    cprint(f"Results saved to: {output_dir}", "green")
    
    # Print summary
    if "base_policy" in results:
        cprint(f"Base Policy - Success Rate: {results['base_policy']['success_rate']:.2%}", "green")
    if "mppi_policy" in results:
        cprint(f"MPPI Policy - Success Rate: {results['mppi_policy']['success_rate']:.2%}", "green")


if __name__ == "__main__":
    main()

