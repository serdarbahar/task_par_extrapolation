# Task Parameter Extrapolation via Learning Inverse Tasks from Forward Demonstrations

This repository includes the source code for the paper "Task Parameter Extrapolation via Learning Inverse Tasks from Forward Demonstrations" by Serdar Bahar, Fatih Doğangün, Matteo Saveriano, Yukie Nagai, and Emre Uğur.

We propose a novel joint learning framework that effectively **transfers knowledge from a forward task to its inverse counterpart** by learning a **common representation for both**. Our method can **invert executions for completely novel tasks** by **leveraging forward-only demonstrations**. We demonstrate the extrapolation capabilities of our framework through ablation studies and experiments in simulated and real-world environments that require complex manipulation skills with a diverse set of objects and tools, where we outperform diffusion-based and multimodal VAE alternatives.

*Preprint:* https://arxiv.org/abs/2603.05576 \
*IEEE Xplore:* https://ieeexplore.ieee.org/document/11685341 \
*Video:* ...

## Installation

```bash
git clone --recursive task_par_extrapolation
cd task_par_extrapolation
uv sync
source .venv/bin/activate
```

## Datasets

Datasets in the LeRobotDataset format for simulation and real-world experiments can be downloaded from HuggingFace: 
> [Simulation](https://huggingface.co/collections/serdarbahar/task-parameter-extrapolation-simulation-dataset), [Real - Tool](https://huggingface.co/collections/serdarbahar/task-parameter-extrapolation-tool-extrapolation-datasets), [Real - Glass Hanging](https://huggingface.co/collections/serdarbahar/task-parameter-extrapolation-glass-hanging-datasets)

### Additional
- [Wandb runs](https://api.wandb.ai/links/serdarbahar-colors/dxgl84z4) for hyperparameter sweeps and experiment runs for diffusion-based baselines.
- Diffusion policy-based baselines are implemented using the [LeRobot library](https://github.com/huggingface/lerobot).
