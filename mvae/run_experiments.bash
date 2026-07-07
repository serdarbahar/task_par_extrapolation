#!/bin/bash

# Directory where the python script saved the configs
CONFIG_DIR="configs/sim_masked_experiments"

# Check if the directory exists
if [ ! -d "$CONFIG_DIR" ]; then
  echo "Error: Directory '$CONFIG_DIR' does not exist."
  echo "Please run 'python generate_grid.py' first."
  exit 1
fi

# Count total configurations
TOTAL_CONFIGS=$(ls -1 "$CONFIG_DIR"/*.yaml 2>/dev/null | wc -l)
CURRENT=1

echo "Found $TOTAL_CONFIGS configurations. Starting grid search..."

# Loop over every yaml file in the directory
for config_file in "$CONFIG_DIR"/*.yaml; do
    echo "================================================================="
    echo " Run $CURRENT of $TOTAL_CONFIGS"
    echo " Config: $config_file"
    echo "================================================================="
    
    # Execute the training script
    # (Update 'train.py' to your actual training script name if different)
    python train.py --config "$config_file"
    
    # Check if the python script exited with an error
    if [ $? -ne 0 ]; then
        echo "================================================================="
        echo "================================================================="
        echo "❌ ERROR: Training failed on $config_file"
        echo "Aborting the rest of the grid search."
        exit 1
    fi
    
    ((CURRENT++))
done

echo "🎉 Grid search completely finished!"