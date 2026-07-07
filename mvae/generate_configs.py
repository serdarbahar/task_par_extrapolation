import yaml
import os
import copy
import itertools

# --- Hyperparameter Grid ---
# paux_values = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]

# # # Model variations (d_model, num_layers)
# model_configs = [
#      {'d_model': 32, 'num_layers': 6},
# #     {'d_model': 32, 'num_layers': 4},
# #     {'d_model': 64, 'num_layers': 8},
# #     {'d_model': 128, 'num_layers': 6}, 
#  ]

latent_dims = [32, 64, 128]

#data_roots = ["./data/1"]

# --- Paths ---
BASE_CONFIG_PATH = 'configs/default.yaml' # Ensure your base config is saved here
OUTPUT_DIR = 'configs/grid_search'

def main():
    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load the base config
    with open(BASE_CONFIG_PATH, 'r') as f:
        base_config = yaml.safe_load(f)

    # Generate all combinations using Cartesian product
    grid = list(itertools.product(paux_values, model_configs, latent_dims))
    
    print(f"Generating {len(grid)} configuration files...")

    for paux, model_config, latent_dim in grid:
        # Update the data root
        config = copy.deepcopy(base_config)

        
        exp_name = f"mvae_sim_{paux}_{model_config['d_model']}_{model_config['num_layers']}_{latent_dim}"
        config['exp_name'] = exp_name
        
        # Save the specific config file
        filename = f"{exp_name}.yaml"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        with open(filepath, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
    print(f"Done! Configs saved to '{OUTPUT_DIR}/'.")

if __name__ == "__main__":
    main()