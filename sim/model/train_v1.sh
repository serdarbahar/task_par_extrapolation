#!/bin/bash
set -e  # exit if any command fails

#uv run -m sim.model.train_perfect_paired_v1 --data_folder 1/ --run_id 1
#uv run -m sim.model.train_perfect_paired_v1 --data_folder 2/ --run_id 1
#uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 1
#uv run -m sim.model.train_perfect_paired_v1 --data_folder 5/ --run_id 1

# uv run -m sim.model.train_perfect_paired --data_folder 1/ --run_id 1
# uv run -m sim.model.train_perfect_paired --data_folder 1/ --run_id 2
# uv run -m sim.model.train_perfect_paired --data_folder 1/ --run_id 3
# uv run -m sim.model.train_perfect_paired --data_folder 1/ --run_id 4
# uv run -m sim.model.train_perfect_paired --data_folder 1/ --run_id 5

# uv run -m sim.model.train_perfect_paired --data_folder 2/ --run_id 1
# uv run -m sim.model.train_perfect_paired --data_folder 2/ --run_id 2
# uv run -m sim.model.train_perfect_paired --data_folder 2/ --run_id 3
# uv run -m sim.model.train_perfect_paired --data_folder 2/ --run_id 4
# uv run -m sim.model.train_perfect_paired --data_folder 2/ --run_id 5

# uv run -m sim.model.train_perfect_paired_v1 --data_folder 3/ --run_id 1
# uv run -m sim.model.train_perfect_paired_v1 --data_folder 3/ --run_id 2
# uv run -m sim.model.train_perfect_paired_v1 --data_folder 3/ --run_id 3
# uv run -m sim.model.train_perfect_paired_v1 --data_folder 3/ --run_id 4
# uv run -m sim.model.train_perfect_paired_v1 --data_folder 3/ --run_id 5

uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 1
uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 2
uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 3
uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 4
uv run -m sim.model.train_perfect_paired_v1 --data_folder 4/ --run_id 5

# uv run -m sim.model.train_perfect_paired --data_folder 5/ --run_id 1
# uv run -m sim.model.train_perfect_paired --data_folder 5/ --run_id 2
# uv run -m sim.model.train_perfect_paired --data_folder 5/ --run_id 3
# uv run -m sim.model.train_perfect_paired --data_folder 5/ --run_id 4
# uv run -m sim.model.train_perfect_paired --data_folder 5/ --run_id 5


