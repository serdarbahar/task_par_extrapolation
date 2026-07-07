from pathlib import Path
import re

import torch
import numpy as np

from sim.simulation.utils import *
import pandas as pd

# Data directory relative to this file
DATA_DIR = Path(__file__).parent.parent / "data"
PREDICTED_DATA_DIR =Path(__file__).parent.parent / "diffusion_traj/1/grid_search"
RESULTS_DIR = Path(__file__).parent.parent / "results"
XFORW, XINV = 0.50, 0.60
object_type = 'cylinder'

errors = []
files_in_grid_search = sorted([f for f in (PREDICTED_DATA_DIR).iterdir() if f.is_file() and f.name.endswith(".npy")])

folder = "1/"



for j in range(len(files_in_grid_search)):

    file = files_in_grid_search[j]

    errors.append([])

    Y2_Test = np.load(DATA_DIR / (folder + "inverse_test_data.npy"))

    predicted_data = np.load(PREDICTED_DATA_DIR / (file.name))

    forward = False
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:

        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        object_type = 'sphere' if modality == 0 else 'box'
        
        for i in indices:

            ground_truth_index = i

            unnormalized_traj = predicted_data[i]
            ground_truth = Y2_Test[ground_truth_index, :, :]

            ground_truth = ground_truth / np.pi
            ground_truth *= 180

            unnormalized_traj = unnormalized_traj / np.pi
            unnormalized_traj *= 180
    
            # 
            mse_value = np.sqrt(np.mean((ground_truth - unnormalized_traj) ** 2, axis=(0, 1))).mean()
            errors[-1].append(mse_value)

errors = np.array(errors)

errors = errors.reshape(len(files_in_grid_search), 30)
table = np.concatenate((errors.mean(axis=1, keepdims=True), errors.std(axis=1, keepdims=True)), axis=1)

# --- Parse filenames and build structured data ---
parsed_rows = []
for file in files_in_grid_search:
    filename = file.name
    
    # Extract the numbers after h, n, and d using regex
    # Pattern looks for "h" followed by digits, "_n" followed by digits, etc.
    match = re.search(r'h(\d+)_n(\d+)_d(\d+)', filename)
    
    if match:
        h_val, n_val, d_val = match.groups()
        parsed_rows.append({
            'Filename': filename,
            'h': int(h_val),
            'n': int(n_val),
            'd': int(d_val)
        })
    else:
        # Fallback just in case a filename doesn't match the format
        parsed_rows.append({
            'Filename': filename,
            'h': None, 'n': None, 'd': None
        })

# Create DataFrames and combine them
df_params = pd.DataFrame(parsed_rows)
df_metrics = pd.DataFrame(table, columns=['Mean', 'Std'])

# Concatenate the parsed parameters with your Mean and Std columns
df = pd.concat([df_params, df_metrics], axis=1)

# Sort by the parameters if you want the CSV neatly ordered (optional)
df = df.sort_values(by=['h', 'n', 'd'])

# --- Save to a CSV file ---
save_path = RESULTS_DIR / "csv/grid_search.csv"

# index=False prevents pandas from writing the row numbers (0, 1, 2...) as a column
df.to_csv(save_path, index=False)