import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from tqdm import tqdm
import os

# --- NEW IMPORTS ---
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.processor import PolicyProcessorPipeline
from lerobot.datasets.lerobot_dataset import LeRobotDataset

grid_search_models_dir = "runs/"

model_dirs = [d for d in os.listdir(grid_search_models_dir) if os.path.isdir(os.path.join(grid_search_models_dir, d))]

rmse_dict = {}

for model_dir in model_dirs:

    if not model_dir.startswith("dpgrid"):
        continue
    print(f"Found model directory: {model_dir}")

    # ---------------- CONFIGURATION ----------------
    CHECKPOINT_PATH = Path(f"runs/{model_dir}/checkpoints/last/pretrained_model")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    # -----------------------------------------------

    print(CHECKPOINT_PATH)

    print(f"Loading model from {CHECKPOINT_PATH}...")
    policy = DiffusionPolicy.from_pretrained(CHECKPOINT_PATH)
    policy.eval()
    policy.to(DEVICE)

    # --- 1. LOAD PROCESSORS ---
    # This automatically loads 'policy_postprocessor.json' and the .safetensors file
    # and sets up the unnormalization logic for you.
    postprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT_PATH,
        config_filename="policy_postprocessor.json"
    )

    preprocessor = PolicyProcessorPipeline.from_pretrained(
        CHECKPOINT_PATH, 
        config_filename="policy_preprocessor.json"
    )

    print("Model and Processors loaded successfully!")

    Y2_Test = torch.tensor(np.load(f"data/1/inverse_test_data.npy"), dtype=torch.float32).to(DEVICE)
    CI_Test = torch.tensor(np.load(f"data/1/perfect_paired/context_pretrained_features_lower_test_dim75.npy"), dtype=torch.float32).to(DEVICE)
    C1_Test = torch.tensor(np.load(f"data/1/context_test_data.npy")[:, 0], dtype=torch.float32).to(DEVICE)
    T = torch.linspace(0, 1, Y2_Test.shape[1], dtype=torch.float32).to(DEVICE)

    all_actions_list = []

    print("Running inference...")


    for episode_idx in tqdm(range(Y2_Test.shape[0])):

        policy.reset()
        action_list = []

        for i in range(Y2_Test.shape[1]):

            # 1. Prepare Tensors (Add batch dim with unsqueeze)
            raw_obs_state = T[i].unsqueeze(0)
            mode = torch.tensor(1.0, dtype=torch.float32).to(DEVICE).unsqueeze(0)  # inverse mode
            position = C1_Test[episode_idx].unsqueeze(0)
            pretrained_context = CI_Test[episode_idx, :].unsqueeze(0)

            raw_env_state = torch.cat([mode.unsqueeze(1), position.unsqueeze(1), pretrained_context], dim=1).to(DEVICE)

            # 2. Preprocess (Normalize)
            # The preprocessor expects a dict of tensors
            inputs = {
                "observation.state": raw_obs_state,
                "observation.environment_state": raw_env_state
            }
            normalized_inputs = preprocessor(inputs)
            
            # 3. Inference
            with torch.no_grad():
                norm_action = policy.select_action(normalized_inputs)

            # 4. Postprocess (Unnormalize)
            raw_action = postprocessor({"action": norm_action})["action"]

            # 5. Store
            action_val = raw_action.cpu().numpy().flatten()
            action_list.append(action_val)
        
        action_list = np.array(action_list)

        all_actions_list.append(action_list)

    all_actions_list = np.array(all_actions_list)

    print("Action list shape:", all_actions_list.shape)
    print("Inference completed, saving results...")
    np.save(f"results_r1/grid_search/{model_dir}.npy", all_actions_list)

    true_actions = Y2_Test.to("cpu").numpy()[:30, :, :]
    rmse = np.sqrt(np.mean((all_actions_list - true_actions) ** 2, axis=(0,1))).mean()
    print(f"RMSE per action dimension: {rmse}")

    rmse_dict[model_dir] = rmse

# write rmse results in increasing order to a text file
with open("results_r1/grid_search/rmse_results.txt", "w") as f:
    for model_dir, rmse in sorted(rmse_dict.items(), key=lambda item: item[1]):
        f.write(f"{model_dir}: {rmse}\n")