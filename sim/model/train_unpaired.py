import torch
import torch.nn.functional as F
import torch.distributions as D
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import math
import importlib
from . import validate_model_unpaired as validate_model
from . import model_unpaired as dual_enc_dec_cnmp
from . import utils
importlib.reload(dual_enc_dec_cnmp)
importlib.reload(utils)
import os
from tqdm import tqdm

folders = ["1/","2/","3/","4/","5/"]

# set mode from command line argument, require the argument to be passed
import sys
if len(sys.argv) < 2:
    raise ValueError("Please provide the mode as a command line argument: 'perfect', 'noisy', or 'unpaired'.")
mode = sys.argv[1]
if mode not in ["perfect", "noisy"]:
    raise ValueError("Invalid mode. Choose from 'perfect' or 'noisy'.")

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "data")

for folder in folders:
    Y1_Paired = torch.tensor(np.load(data_path + "/" + mode + "_unpaired/forward_" + mode + "_unpaired_data.npy"), dtype=torch.float32)
    Y2_Paired = torch.tensor(np.load(data_path + "/" + mode + "_unpaired/inverse_" + mode + "_unpaired_data.npy"), dtype=torch.float32)

    Y1_Extra = torch.tensor(np.load(data_path + "/" + folder + "forward_extra_data.npy"), dtype=torch.float32)
    Y2_Extra = torch.tensor(np.load(data_path + "/" + folder + "inverse_extra_data.npy"), dtype=torch.float32)

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

    F_CI = torch.tensor(np.load(data_path + "/" + folder + mode + "_unpaired/forward_context_pretrained_features_lower_train_dim75.npy"), dtype=torch.float32)
    I_CI = torch.tensor(np.load(data_path + "/" + folder + mode + "_unpaired/inverse_context_pretrained_features_lower_train_dim75.npy"), dtype=torch.float32)

    F_C1_Paired = torch.tensor(np.load(data_path + "/" + mode + "_unpaired/forward_context_" + mode + "_unpaired_data.npy"), dtype=torch.float32)[:, [0]]
    I_C1_Paired = torch.tensor(np.load(data_path + "/" + mode + "_unpaired/inverse_context_" + mode + "_unpaired_data.npy"), dtype=torch.float32)[:, [0]]
    F_C1_Extra = torch.tensor(np.load(data_path + "/" + folder + "context_extra_data.npy"), dtype=torch.float32)[:, [0]]
    I_C1_Extra = torch.tensor(np.load(data_path + "/" + folder + "context_extra_data.npy"), dtype=torch.float32)[:, [0 if mode == "perfect" else 1]]

    F_C1 = torch.cat((F_C1_Paired, F_C1_Extra), dim=0)
    I_C1 = torch.cat((I_C1_Paired, I_C1_Extra), dim=0)

    F_C1 = (F_C1 - (-0.15)) / (0.30)
    I_C1 = (I_C1 - (-0.15)) / (0.30)
    F_C = torch.cat((F_C1, F_CI), dim=-1)
    I_C = torch.cat((I_C1, I_CI), dim=-1)

    for dim in range(Y1.shape[2]):
        min_dim = torch.minimum(Y1[:, :, dim].min(), Y2[:, :, dim].min())
        max_dim = torch.maximum(Y1[:, :, dim].max(), Y2[:, :, dim].max())
        Y1[:, :, dim] = (Y1[:, :, dim] - min_dim) / (max_dim - min_dim)
        Y2[:, :, dim] = (Y2[:, :, dim] - min_dim) / (max_dim - min_dim)
        #print(f"Dimension {dim}: min={min_dim}, max={max_dim}")

    num_demo = Y1.shape[0]
    time_len = Y1.shape[1]

    X1 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)
    X2 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)

    valid_inverses = [True for i in range(60)] + [False for i in range(20)]

    d_x = 1
    d_param = F_C.shape[1]
    d_y1 = Y1.shape[2]
    d_y2 = Y2.shape[2]

    OBS_MAX = 10
    d_N = num_demo

    # last 20 traj are extra
    # poke: 60-63
    # push: 64-72
    # pick: 73-80
    validation_indices = [66, 70, 74, 76]   

    demo_data = [X1, X2, Y1, Y2, F_C, I_C]


    importlib.reload(dual_enc_dec_cnmp)
    importlib.reload(utils)

    def train(model, optimizer, scheduler, EPOCHS, run_id, unpaired_traj=True):

        errors = []
        losses = []
        
        for i in tqdm(range(EPOCHS)):

            extra_pass = False
            if unpaired_traj:
                p = np.random.random_sample()
                if p < 0.20:
                    extra_pass = True

            obs, params, mask, x_tar, y_tar_f, y_tar_i, extra_pass = dual_enc_dec_cnmp.get_training_sample(extra_pass, validation_indices, 
                                                                    valid_inverses, demo_data, OBS_MAX, d_N, d_x, d_y1, d_y2, d_param, time_len)
            optimizer.zero_grad()
            output, L_F, L_I, extra_pass = model(obs, params, mask, x_tar, extra_pass)
            
            loss = dual_enc_dec_cnmp.loss(output, y_tar_f, y_tar_i, d_y1, d_y2, d_param, L_F.squeeze(1), L_I.squeeze(1), extra_pass)
            loss.backward()
            optimizer.step()
            scheduler.step()

            if i > 35000 and i % 100 == 0:
                epoch_val_error = validate_model.val_only_extra(model, validation_indices, i, demo_data, 
                                                                d_x, d_y1, d_y2, d_param)
                errors.append(epoch_val_error)
                losses.append(loss.item())

                if min(errors) == errors[-1]:
                    tqdm.write(f"Saved model epoch {i}, Train loss: {loss.item():6f}, Validation error: {epoch_val_error:6f}") 
                    torch.save(model.state_dict(), f'save/{folder}run{run_id}/{mode}_unpaired.pth')
        
        import sys
        os.makedirs(f'logs/{folder}run{run_id}', exist_ok=True)
        sys.stdout = open(f'logs/{folder}run{run_id}/unpaired_{mode}_train_log.txt', 'w')

        return errors, losses
                
    from torch.optim.lr_scheduler import LambdaLR

    for run_id in range(1,2):
        os.makedirs(f'save/{folder}run{run_id}', exist_ok=True)
        errors = []
        losses = []
        errors_with_latent = []

        EPOCHS = 80_000
        learning_rate = 1e-3
        model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-2)
        scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1 if epoch < 40_000 else 5e-1)

        train(model, optimizer, scheduler, EPOCHS, run_id, unpaired_traj=True)