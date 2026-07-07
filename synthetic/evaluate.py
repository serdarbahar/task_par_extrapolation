import os
import re
import glob
import torch
import matplotlib.pyplot as plt
import numpy as np
import dual_enc_dec_cnmp as dual_enc_dec_cnmp
import model_predict

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

valid_inverses = torch.tensor(
        [True for _ in range(10)] + [False for _ in range(1)], 
        dtype=torch.bool, 
        device=device
    )


# Added d_x definition to prevent NameError in predict_inverse
d_x = 1
d_y1, d_y2, d_param = 1, 1, 2
time_len = 200
num_exp = 20
amplitude_min = 0.1
amplitude_max = 0.25

T = torch.linspace(0, 1, time_len, device=device)
T_ = torch.linspace(0, np.pi, time_len, device=device)

folder_path = 'save/'
model_files = glob.glob(os.path.join(folder_path, 'extra_model_*.pth'))
results = {}

for file_path in model_files:
    filename = os.path.basename(file_path)
    
    # Parse filename for SEED, OBSMAX, and PAUX
    match = re.match(r'extra_model_(\d+)_(\d+)_([\d\.]+)\.pth', filename)
    if not match:
        ValueError(f"Filename {filename} does not match expected pattern 'extra_model_SEED_OBSMAX_PAUX.pth'")
        break
        
    seed = int(match.group(1))
    obs_max = int(match.group(2))
    p_aux = float(match.group(3))
    
    config = (obs_max, p_aux)
    if config not in results:
        results[config] = []
        
    best_model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x=d_x, d_y1=d_y1, d_y2=d_y2, d_param=d_param, d_N=11, batch_size=16,
        time_len=time_len, device=device, obs_max=obs_max, demo_data=None, valid_inverses=valid_inverses, unpaired_traj=None, p_aux=p_aux)
    best_model.load_state_dict(torch.load(file_path, weights_only=True, map_location=device))
    best_model = best_model.to(device)
    best_model.eval()

    np.random.seed(0)
    errors = np.zeros(num_exp)
    
    for i in range(num_exp):
        amplitude = np.random.uniform(amplitude_min, amplitude_max)
        num_obs = np.random.randint(0, max(1, obs_max)) + 1 
        obs_indices = np.random.choice(time_len, num_obs, replace=False)
        forward_traj = amplitude * (torch.sin(1.5*T_) + T_)
        inverse_traj = amplitude * (torch.sin(1.5*(np.pi - T_)) + (np.pi - T_))
        context = torch.zeros((1, d_param), device=device)
        context[0, 1] = amplitude

        conditions = []
        for j in range(num_obs):
            conditions.append([])   
            conditions[-1].append([T[obs_indices[j]].item()])
            conditions[-1].append(forward_traj[obs_indices[j]])

        inverse, _ = model_predict.predict_inverse(best_model, time_len, context, conditions, d_x, d_y1, d_y2)
        errors[i] = torch.nn.functional.mse_loss(inverse.flatten(), inverse_traj.to(device)).item()

    model_mean_error = errors.mean()

    results[config].append(errors)

# Report the final aggregated results
print(f"{'OBS_MAX':<10} | {'P_AUX':<10} | {'Mean Error':<15} | {'Std Dev':<15}")
print("-" * 75)

all_errors = []

for config, errors in sorted(results.items()):
    obs_max, p_aux = config

    avg_errors = np.array(errors).mean(axis=0)

    all_errors.append(avg_errors)
    
    # Mean and standard deviation across the seeds
    overall_mean = np.mean(avg_errors)
    overall_std = np.std(avg_errors)
    
    print(f"{obs_max:<10} | {p_aux:<10} | {overall_mean:<15.6f} | {overall_std:<15.6f}")

all_errors = np.array(all_errors)
all_errors = all_errors.reshape(4, 11, -1)
print(all_errors.shape)
np.save("errors.npy", all_errors)

print("\nProcessing complete.")
