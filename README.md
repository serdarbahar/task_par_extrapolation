# RAL 2026 Codebase

This repository contains the code for the RAL 2026 paper, organized into three Python packages:
- `real` - Real robot experiments
- `sim` - Simulation experiments  
- `synthetic` - Synthetic data experiments

## Installation

Install the packages in development mode from the `code` directory:

```bash
cd code
pip install -e .
```

This will install all three packages (`real`, `sim`, `synthetic`) and their dependencies.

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
```

## Running Scripts

Scripts can be run from anywhere once installed. For example:

```bash
# Run from any directory
python -m sim.simulation.evaluate.object_error_noisy_paired
```

Or navigate to the script directory and run directly:

```bash
cd sim/simulation/evaluate
python object_error_noisy_paired.py
```

**Note**: Scripts that use relative data paths (like `data/...`) should still be run from their original directories to ensure the data files are found correctly.

## Project Structure

```
code/
├── pyproject.toml          # Package configuration
├── README.md
├── real/                   # Real robot experiments
│   ├── __init__.py
│   ├── model/             # Model definitions and training
│   │   ├── __init__.py
│   │   ├── dual_enc_dec_cnmp.py
│   │   ├── model_predict.py
│   │   └── ...
│   └── real_robot/        # Robot control code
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
│   └── lerobot/           # LeRobot integration
│       └── __init__.py
└── synthetic/             # Synthetic data experiments
    ├── __init__.py
    ├── dual_enc_dec_cnmp.py
    └── ...
```

## Development

To add new modules, make sure to:
1. Use relative imports within packages: `from . import module_name`
2. Use absolute imports when importing across packages: `from sim.model import model_predict`
