# ACT Policy Training on PushT Dataset

This project trains an ACT (Action Chunking with Transformers) policy on the LeRobot PushT dataset.

## Setup

### Prerequisites
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

1. **Sync dependencies with uv:**
   ```bash
   uv sync
   ```

   This will install lerobot from the local cloned repository along with the `pusht` extra dependencies.

2. **Verify installation:**
   ```bash
   uv run python -c "from lerobot.policies.act.modeling_act import ACTPolicy; print('ACT Policy imported successfully!')"
   ```

## Training

### Quick Start

Train ACT on PushT dataset:

```bash
uv run python scripts/train_act_pusht.py
```

### Using LeRobot CLI

You can also use the built-in lerobot training command:

```bash
uv run lerobot-train \
    --policy.type=act \
    --dataset.repo_id=lerobot/pusht \
    --policy.push_to_hub=false
```

### Configuration Options

The training script supports various configuration options:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--output-dir` | `outputs/` | Directory to save checkpoints |
| `--steps` | 100000 | Total training steps |
| `--batch-size` | 64 | Training batch size |
| `--lr` | 1e-4 | Learning rate |
| `--chunk-size` | 100 | Action chunk size for ACT |
| `--wandb` | False | Enable W&B logging |

## Project Structure

```
ACT-PushT-FRAME-TRAIN/
├── pyproject.toml          # Project configuration
├── lerobot/                 # Cloned LeRobot repository
├── scripts/
│   └── train_act_pusht.py  # Training script
├── outputs/                 # Training outputs (created during training)
└── README.md
```

## References

- [LeRobot Documentation](https://huggingface.co/docs/lerobot/index)
- [ACT Policy Paper](https://arxiv.org/abs/2304.13705)
- [PushT Environment](https://github.com/huggingface/gym-pusht)
