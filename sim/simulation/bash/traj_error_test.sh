#!/bin/bash
set -e  # exit if any command fails

echo "---Starting trajectory error testing perfect paired---"
python traj_error_perfect_paired.py

echo "---Starting trajectory error testing noisy paired---"
python traj_error_noisy_paired.py

echo "---Starting trajectory error testing perfect unpaired---"
python traj_error_unpaired.py perfect

echo "---Starting trajectory error testing noisy unpaired---"
python traj_error_unpaired.py noisy