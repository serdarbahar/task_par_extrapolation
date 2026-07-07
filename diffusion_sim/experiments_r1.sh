#!/usr/bin/env bash
set -e

# GPU 0 queue
(
  export CUDA_VISIBLE_DEVICES=0
  lerobot-train --config_path=config/6/simulation_train_config.json
  lerobot-train --config_path=config/6/dpgrid_h64_n4_d1024.json
  lerobot-train --config_path=config/7/simulation_train_config.json
  lerobot-train --config_path=config/7/dpgrid_h64_n4_d1024.json
  lerobot-train --config_path=config/8/simulation_train_config.json
) &

# GPU 1 queue
(
  export CUDA_VISIBLE_DEVICES=1
  lerobot-train --config_path=config/6/simulation_train_config_dual.json
  lerobot-train --config_path=config/7/simulation_train_config_dual.json
  lerobot-train --config_path=config/8/dpgrid_h64_n4_d1024.json
  lerobot-train --config_path=config/8/simulation_train_config_dual.json
) &

wait