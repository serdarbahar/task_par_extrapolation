#!/bin/bash
set -e  # exit if any command fails

#python train_perfect_paired.py
#echo "---Starting training perfect paired---"
#echo "---Starting training noisy paired---"

#python train_noisy_paired.py

#echo "---Starting training unpaired perfect---"
#python train_unpaired.py perfect

echo "---Starting training unpaired noisy---"
python train_noisy_paired.py
python train_unpaired.py noisy

echo "---Training completed---"