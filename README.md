# Task Parameter Extrapolation via Learning Inverse Tasks from Forward Demonstrations

This repository contains the code for the proposed model and conducted experiments for our submitted manuscript to RAL 2026 titled 'Task Parameter Extrapolation via Learning Inverse Tasks from Forward Demonstrations'. The code base is organized into three Python packages:
- `real` - Real robot experiments
- `sim` - Simulation experiments  
- `synthetic` - Synthetic data experiments

## Requirements

- Python >= 3.12
- Conda

## Installation

### 1. Clone with submodules

Clone the repo with "--recurse-submodules flag".

If you already cloned without submodules:
```bash
git submodule update --init --recursive
```

### 2. Create conda environment

```bash
conda create -n lerobot_env python=3.12 -y
conda activate lerobot_env
```

### 3. Install packages

```bash
# Install lerobot (custom fork with modifications)
pip install -e ./lerobot

# Install main packages (real, sim, synthetic)
pip install -e .
```

## Usage

After installation, you can import modules from anywhere:

```python
# Import from simulation package
from sim.simulation import environment
from sim.simulation.utils import get_context_data
from sim.model import model_noisy_paired as dual_enc_dec_cnmp
from sim.model import model_predict

# Import from real robot package  
from real.model import dual_enc_dec_cnmp
from real.model import model_predict

# Import from synthetic package
from synthetic import dual_enc_dec_cnmp
from synthetic import utils

# Import from lerobot (diffusion policies)
from lerobot.policies.dual_diffusion.modeling_dual_diffusion import DualDiffusionPolicy
```

## Running Scripts

Example:

```bash
conda activate lerobot_env

# Run from any directory
python -m sim.simulation.evaluate.object_error_noisy_paired

# Run lerobot validation
python -m sim.from_lerobot.val_sim_dual --run_name <name> --epoch <num> --data_id <id>
```

## Project Structure

```
code/
├── pyproject.toml          # Package configuration
├── README.md
├── lerobot/                # LeRobot submodule (custom fork)
├── real/                   # Real robot experiments
│   ├── __init__.py
│   ├── model/             # Model definitions and training
│   │   ├── __init__.py
│   │   ├── dual_enc_dec_cnmp.py
│   │   ├── model_predict.py
│   │   └── ...
│   └── real_robot/        # Real robot data
│       └── __init__.py
├── sim/                    # Simulation experiments
│   ├── __init__.py
│   ├── model/             # Model definitions
│   │   ├── __init__.py
│   │   ├── model_noisy_paired.py
│   │   ├── model_perfect_paired.py
│   │   └── ...
│   ├── simulation/        # MuJoCo simulation
│   │   ├── __init__.py
│   │   ├── environment.py
│   │   ├── evaluate/      # Evaluation scripts
│   │   └── ...
│   └── from_lerobot/      # LeRobot integration for diffusion-based baselines
│       └── __init__.py
└── synthetic/             # Synthetic data experiments
    ├── __init__.py
    ├── dual_enc_dec_cnmp.py
    └── ...
```

