#!/usr/bin/env python
"""
Train ACT Policy on PushT Dataset

This script trains an Action Chunking with Transformers (ACT) policy on the
LeRobot PushT dataset. The PushT task involves pushing a T-shaped block to
match a target pose.

Usage:
    # Using this script directly
    python scripts/train_act_pusht.py

    # Or using lerobot CLI (recommended)
    lerobot-train --policy.type=act --dataset.repo_id=lerobot/pusht --env.type=pusht

For more options, see:
    lerobot-train --help
"""

import argparse
import subprocess
import sys
from pathlib import Path


def get_default_output_dir():
    """Generate a default output directory with timestamp."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("outputs") / f"act_pusht_{timestamp}"


def build_train_command(args):
    """Build the lerobot-train command with all arguments."""
    cmd = [
        "lerobot-train",
        "--policy.type=act",
        f"--dataset.repo_id={args.dataset_repo_id}",
    ]
    
    # Environment configuration for evaluation during training
    if args.env_type:
        cmd.append(f"--env.type={args.env_type}")
    
    # Output directory
    if args.output_dir:
        cmd.append(f"--output_dir={args.output_dir}")
    
    # Training hyperparameters
    cmd.extend([
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--seed={args.seed}",
        f"--num_workers={args.num_workers}",
    ])
    
    # ACT-specific hyperparameters
    cmd.extend([
        f"--policy.chunk_size={args.chunk_size}",
        f"--policy.n_action_steps={args.n_action_steps}",
        f"--policy.dim_model={args.dim_model}",
        f"--policy.n_heads={args.n_heads}",
        f"--policy.n_encoder_layers={args.n_encoder_layers}",
        f"--policy.n_decoder_layers={args.n_decoder_layers}",
        f"--policy.latent_dim={args.latent_dim}",
        f"--policy.kl_weight={args.kl_weight}",
        f"--policy.dropout={args.dropout}",
    ])
    
    # Learning rate
    cmd.append(f"--policy.optimizer_lr={args.lr}")
    
    # Evaluation and logging frequency
    if args.eval_freq > 0:
        cmd.append(f"--eval_freq={args.eval_freq}")
    cmd.append(f"--log_freq={args.log_freq}")
    cmd.append(f"--save_freq={args.save_freq}")
    
    # WandB configuration
    if args.wandb:
        cmd.append("--wandb.enable=true")
        if args.wandb_project:
            cmd.append(f"--wandb.project={args.wandb_project}")
        if args.wandb_entity:
            cmd.append(f"--wandb.entity={args.wandb_entity}")
    
    # Hub configuration
    if args.push_to_hub:
        cmd.append("--policy.push_to_hub=true")
        if args.repo_id:
            cmd.append(f"--policy.repo_id={args.repo_id}")
    else:
        cmd.append("--policy.push_to_hub=false")
    
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Train ACT Policy on PushT dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Dataset configuration
    parser.add_argument(
        "--dataset-repo-id", 
        default="lerobot/pusht",
        help="HuggingFace dataset repository ID"
    )
    
    # Environment for evaluation
    parser.add_argument(
        "--env-type",
        default="pusht",
        help="Environment type for evaluation during training"
    )
    
    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs"
    )
    
    # Training configuration
    parser.add_argument("--steps", type=int, default=10000, help="Total training steps")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--seed", type=int, default=1000, help="Random seed")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    
    # ACT-specific hyperparameters
    parser.add_argument("--chunk-size", type=int, default=100, help="Action chunk size")
    parser.add_argument("--n-action-steps", type=int, default=100, help="Number of action steps to execute")
    parser.add_argument("--dim-model", type=int, default=512, help="Transformer model dimension")
    parser.add_argument("--n-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--n-encoder-layers", type=int, default=4, help="Number of encoder layers")
    parser.add_argument("--n-decoder-layers", type=int, default=1, help="Number of decoder layers")
    parser.add_argument("--latent-dim", type=int, default=32, help="VAE latent dimension")
    parser.add_argument("--kl-weight", type=float, default=10.0, help="KL divergence weight")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    
    # Evaluation and logging
    parser.add_argument("--eval-freq", type=int, default=1000, help="Evaluation frequency (0 to disable)")
    parser.add_argument("--log-freq", type=int, default=50, help="Logging frequency")
    parser.add_argument("--save-freq", type=int, default=1000, help="Checkpoint save frequency")
    
    # WandB configuration
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--wandb-project", type=str, default="act-pusht", help="WandB project name")
    parser.add_argument("--wandb-entity", type=str, default=None, help="WandB entity/team")
    
    # Hub configuration
    parser.add_argument("--push-to-hub", action="store_true", help="Push model to HuggingFace Hub")
    parser.add_argument("--repo-id", type=str, default=None, help="HuggingFace repo ID for pushing model")
    
    # Other options
    parser.add_argument("--dry-run", action="store_true", help="Print command without executing")
    
    args = parser.parse_args()
    
    # Build the command
    cmd = build_train_command(args)
    
    print("=" * 60)
    print("ACT Policy Training on PushT Dataset")
    print("=" * 60)
    print("\nCommand:")
    print(" ".join(cmd))
    print()
    
    if args.dry_run:
        print("(Dry run - command not executed)")
        return 0
    
    # Execute the training command
    print("Starting training...\n")
    result = subprocess.run(cmd)
    
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
