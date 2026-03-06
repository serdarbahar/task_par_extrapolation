import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import traceback

# --- Configuration ---
FOLDER_NAMES = [
    'hook_forward', 'hook_inverse', 
    'L_forward', 'L_inverse', 
    'stick_forward', 'stick_inverse', 
    'tilted_forward', 'tilted_inverse'
]
BASE_DATA_PATH = '.' 
OUTPUT_PATH = '.'
TARGET_TIMESTEPS = 200

def process_and_save_data(base_path, output_path, folder_names, target_timesteps):


    print(f"Starting data processing and saving...\n")
    os.makedirs(output_path, exist_ok=True)

    for folder_name in folder_names:
        folder_path = os.path.join(base_path, folder_name)
        
        if not os.path.isdir(folder_path):
            print(f"⚠️  Warning: Folder not found, skipping: {folder_name}")
            continue

        print(f"--- Processing folder: {folder_name} ---")
        
        context_file_path = os.path.join(folder_path, f"{folder_name}_xy.txt")
        if not os.path.exists(context_file_path):
            print(f"  -> ❌ CRITICAL: Context file '{os.path.basename(context_file_path)}' not found. Cannot process this folder.")
            print("-" * (25 + len(folder_name)) + "\n")
            continue

        try:
            context_df = pd.read_csv(context_file_path, header=0, skipinitialspace=True)
            context_df.columns = ['Filename', 'X_Coordinate', 'Y_Coordinate']
            coordinates = context_df[['X_Coordinate', 'Y_Coordinate']].to_numpy()

            if folder_name.endswith('_inverse'):
                base_filenames = [f.replace('_before.png', '_smooth.csv') for f in context_df['Filename']]
            else:
                base_filenames = [f.replace('_after.png', '_smooth.csv') for f in context_df['Filename']]

            processed_trajectories = []
            for traj_filename in base_filenames:
                traj_filepath = os.path.join(folder_path, traj_filename)

                print(f"  -> Processing trajectory file: {os.path.basename(traj_filepath)}")
                
                df = pd.read_csv(traj_filepath, header=0, engine='python')

                if df.shape[1] > 7:
                    df = df.iloc[:, :7]

                trajectory_data = df.to_numpy()

                x_original = np.linspace(0, 1, trajectory_data.shape[0])
                x_new = np.linspace(0, 1, target_timesteps)
                f = interp1d(x_original, trajectory_data, axis=0, kind='linear', fill_value="extrapolate")
                interpolated_data = f(x_new)
                processed_trajectories.append(interpolated_data)
            
            final_trajectory_array = np.array(processed_trajectories)
            
            # Final check to ensure the shape is correct before saving
            if final_trajectory_array.shape[2] != 7:
                raise ValueError(f"Processed array has incorrect number of features ({final_trajectory_array.shape[2]}), expected 7.")
            
            output_traj_file = os.path.join(output_path, f"{folder_name}.npy")
            np.save(output_traj_file, final_trajectory_array)
            print(f"  -> Trajectories: Saved {final_trajectory_array.shape} array to '{os.path.basename(output_traj_file)}'")

            output_context_file = os.path.join(output_path, f"{folder_name}_context.npy")
            np.save(output_context_file, coordinates)
            print(f"  -> Context:      Saved {coordinates.shape} array to '{os.path.basename(output_context_file)}'")

        except Exception as e:
            print(f"  -> ❌ An error occurred while processing folder '{folder_name}': {e}")
            traceback.print_exc()

        print("-" * (25 + len(folder_name)) + "\n")

# --- Execution ---
if __name__ == "__main__":
    process_and_save_data(
        base_path=BASE_DATA_PATH,
        output_path=OUTPUT_PATH,
        folder_names=FOLDER_NAMES,
        target_timesteps=TARGET_TIMESTEPS
    )
    print("\nProcessing complete.")