import yaml
import os
import copy
import itertools
import math

from generate_configs import OUTPUT_DIR

ALL_MODELS_DIR = 'runs/grid_search_runs'

results = []

def main():
    model_dirs = [d for d in os.listdir(ALL_MODELS_DIR) if os.path.isdir(os.path.join(ALL_MODELS_DIR, d))]
    print(f"Found {len(model_dirs)} model directories in '{ALL_MODELS_DIR}/'.")

    for model_dir in model_dirs:

        #if not model_dir.startswith('mvae_sim'):
        #    continue

        config_path = os.path.join(ALL_MODELS_DIR, model_dir, 'config.resolved.yaml')
        if not os.path.isfile(config_path):
            ValueError(f"Config file not found: {config_path}")
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        metrics_path = os.path.join(ALL_MODELS_DIR, model_dir, 'logs', 'version_0', 'metrics.csv')
        if not os.path.isfile(metrics_path):
            ValueError(f"Metrics file not found: {metrics_path}")
        
        with open(metrics_path, 'r') as f:
            lines = f.readlines()
            header = lines[0].strip().split(',')
            values = lines[-1].strip().split(',')
            metrics = dict(zip(header, values))

        result = {
            #'d_model': config['model']['d_model'],
            #'num_layers': config['model']['num_layers'],
            #'latent_dim': config['model']['latent_dim'],
            #'paux': config['data']['paux'],
            'experiment': config['exp_name'],
            'inv_traj_task_only_rmse': (180 / math.pi) * float(metrics.get('test/inv_traj_task_only_rmse', float('nan'))),
            'inv_traj_from_fwd_rmse': (180 / math.pi) * float(metrics.get('test/inv_traj_rmse', float('nan'))),
        }
        results.append(result)

    # Sort results by metric (lower is better), save results to a file
    results.sort(key=lambda x: x['inv_traj_from_fwd_rmse'])

    average_res = {
        'experiment': 'average',
        'inv_traj_task_only_rmse': sum(r['inv_traj_task_only_rmse'] for r in results) / len(results),
        'inv_traj_from_fwd_rmse': sum(r['inv_traj_from_fwd_rmse'] for r in results) / len(results),
    }
    results.append(average_res)

    output_path = os.path.join(OUTPUT_DIR, 'grid_search_results.yaml')
    with open(output_path, 'w') as f:
        yaml.dump(results, f)
    print(f"Saved evaluation results to '{output_path}'.")
if __name__ == "__main__":
    main()