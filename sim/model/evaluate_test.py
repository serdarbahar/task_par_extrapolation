import torch
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R

from sim.model import model_predict

# Adjust DATA_DIR as needed based on where this script lives
DATA_DIR = Path(__file__).parent / "data"

def evaluate_robust_val_error(model, data_folder="1/"):
    """
    Evaluates a trained model on the robust test set.
    Returns the mean RMSE across all objects and modalities.
    """
    model.eval()
    
    # Configuration
    XFORW, XINV = 0.50, 0.60
    forward = False
    time_len = 200
    d_x = 1
    d_y1 = 8
    d_y2 = 8

    errors = []

    # 1. Load Data for Normalization Bounds
    Y1_Paired = torch.tensor(np.load(DATA_DIR / "perfect_paired/forward_perfect_paired_data.npy"), dtype=torch.float32)
    Y2_Paired = torch.tensor(np.load(DATA_DIR / "perfect_paired/inverse_perfect_paired_data.npy"), dtype=torch.float32)
    Y1_Extra = torch.tensor(np.load(DATA_DIR / (data_folder + "forward_extra_data.npy")), dtype=torch.float32)
    Y2_Extra = torch.tensor(np.load(DATA_DIR / (data_folder + "inverse_extra_data.npy")), dtype=torch.float32)

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

    # 2. Load Test Data
    Y1_Test = torch.tensor(np.load(DATA_DIR / (data_folder + "forward_test_data.npy")), dtype=torch.float32)
    Y2_Test = np.load(DATA_DIR / (data_folder + "inverse_test_data.npy"))
    context_test_data = np.load(DATA_DIR / (data_folder + "perfect_paired/context_pretrained_features_lower_test_dim75.npy"))
    high_level_test_context_data = np.load(DATA_DIR / (data_folder + "high_level_test_context_data.npy"))

    # 3. Calculate Normalization Values
    normalization_values = {"traj": {}, "context": {}}
    for i in range(Y1.shape[2]):
        normalization_values["traj"][i] = {
            "min": min(Y1[:, :, i].min(), Y2[:, :, i].min()),
            "max": max(Y1[:, :, i].max(), Y2[:, :, i].max())
        }
    normalization_values["context"][0] = {"min": -0.15, "max": 0.15}

    # 4. Evaluate Across Modalities
    modalities = [0, 1, 2]  # sphere, box, cylinder
    for modality in modalities:
        indices = [i for i in range(0, 10)] if modality == 0 else ([i for i in range(10, 20)] if modality == 1 else [i for i in range(20, 30)])
        
        for i in indices:
            y_position = high_level_test_context_data[i, 6]
            
            # Prepare context
            context_data = torch.zeros((1, 75 + 1), dtype=torch.float32)
            context_data[0, 0] = (y_position - normalization_values['context'][0]['min']) / \
                                 (normalization_values['context'][0]['max'] - normalization_values['context'][0]['min'])
            context_data[0, 1:] = torch.tensor(context_test_data[i, :], dtype=torch.float32)

            # Prepare condition points
            condition_points = []
            T = torch.linspace(0, 1, steps=time_len).unsqueeze(1)
            for t in range(1): # Only conditioning on the first point based on your script
                condition_points.append([T[t].item(), Y1_Test[i, t, :]])

            # Predict
            with torch.no_grad():
                if forward:
                    traj = model_predict.predict_forward(
                        model=model, time_len=time_len, context=context_data,
                        condition_points=condition_points, d_x=d_x, d_y1=d_y1, d_y2=d_y2)
                else:
                    traj = model_predict.predict_inverse(
                        model=model, time_len=time_len, context=context_data,
                        condition_points=condition_points, d_x=d_x, d_y1=d_y1, d_y2=d_y2)

            traj_mean, _ = traj

            # Unnormalize predictions
            unnormalized_traj = np.zeros_like(traj_mean)
            for j in range(traj_mean.shape[0]):
                for k in range(traj_mean.shape[1]):
                    unnormalized_traj[j, k] = traj_mean[j, k] * (normalization_values['traj'][k]['max'] - 
                                              normalization_values['traj'][k]['min']) + normalization_values['traj'][k]['min']
                
            # Ground truth and unit scaling (Radians to Degrees)
            ground_truth = Y2_Test[i, :, :]
            ground_truth = (ground_truth / np.pi) * 180
            unnormalized_traj = (unnormalized_traj / np.pi) * 180

            # Calculate RMSE
            rmse_value = np.mean((ground_truth - unnormalized_traj) ** 2) ** 0.5
            errors.append(rmse_value)

    mean_test_error = np.array(errors).mean()
    return mean_test_error