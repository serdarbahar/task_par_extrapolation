import torch
import torch.nn.functional as F
import torch.distributions as D
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import math
import importlib
from . import validate_model
from . import dual_enc_dec_cnmp
from . import utils
# Import tqdm for progress bars
from tqdm import tqdm

importlib.reload(dual_enc_dec_cnmp)
importlib.reload(utils)

folders = ["unstructured", "paired", "complete"]
seeds = [0, 2, 4, 6, 8]

# Wrap the outer loops with tqdm to show progress through folders and seeds
for folder in tqdm(folders, desc="Folders"):
    for seed in tqdm(seeds, desc=f"Seeds in {folder}", leave=False):

        forward_path = f"/{folder}/Y1_{folder.capitalize()}_{seed}.npy"
        inverse_path = f"/{folder}/Y2_{folder.capitalize()}_{seed}.npy"

        Y1 = torch.tensor(np.load("data" + forward_path), dtype=torch.float32)
        Y2 = torch.tensor(np.load("data" + inverse_path), dtype=torch.float32)

        num_demo = Y1.shape[0]
        time_len = Y1.shape[1]

        X1 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)
        X2 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)

        valid_inverses = [True for i in range(10)]# + [False for i in range(20)]

        d_x = 1
        d_y1 = Y1.shape[2]
        d_y2 = Y2.shape[2]

        OBS_MAX = 10
        d_N = num_demo

        validation_indices = [7] #+ [i for i in range(14)]

        demo_data = [X1, X2, Y1, Y2]

        importlib.reload(dual_enc_dec_cnmp)
        importlib.reload(utils)

        errors = []
        losses = []
        errors_with_latent = []

        def train(model, optimizer, scheduler, EPOCHS, save_path):
            error = 0
            
            # Create a tqdm progress bar for the training loop
            progress_bar = tqdm(range(EPOCHS), desc=f"Training {folder}-{seed}", leave=False)
            
            for i in progress_bar:
                extra_pass = False

                obs, mask, x_tar, y_tar_f, y_tar_i, extra_pass = dual_enc_dec_cnmp.get_training_sample(extra_pass, validation_indices, 
                                                                        valid_inverses, demo_data, OBS_MAX, d_N, d_x, d_y1, d_y2, time_len)
                optimizer.zero_grad()
                output, L_F, L_I, extra_pass = model(obs, mask, x_tar, extra_pass)
                
                loss = dual_enc_dec_cnmp.loss(output, y_tar_f, y_tar_i, d_y1, d_y2, L_F.squeeze(1), L_I.squeeze(1), extra_pass)
                loss.backward()
                optimizer.step()
                scheduler.step()

                if i % 100 == 0 and i > 0:
                    losses.append(loss.item())
                    error = validate_model.val(model, validation_indices, i, demo_data, d_x, d_y1, d_y2)
                    errors.append(error)
                    
                    # Update the progress bar with the latest loss and error
                    progress_bar.set_postfix(loss=loss.item(), val_error=error.item())

                    if errors[-1] == min(errors):
                        # Use tqdm.write to print messages without breaking the progress bar
                        #tqdm.write(f'Saving model at epoch {i}')
                        #tqdm.write(f'Train loss: {loss.item()}')  
                        #tqdm.write(f'Val loss: {error.item()}')
                        torch.save(model.state_dict(), save_path + '.pth')
                    elif i % 2_000 == 0:
                        pass
                        #tqdm.write(f'Epoch: {i}, Train loss: {loss.item()}, Val loss: {error.item()}')

        import model_predict
        import loss_utils
        importlib.reload(dual_enc_dec_cnmp)
        importlib.reload(utils)
        importlib.reload(loss_utils)
        importlib.reload(model_predict)
        importlib.reload(validate_model)
        from torch.optim.lr_scheduler import LambdaLR

        errors = []
        losses = []
        errors_with_latent = []

        EPOCHS = 70_000
        learning_rate = 5e-4
        model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-2)
        scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1 if epoch < 30_000 else 1e-1 if epoch < 250_000 else 1e-2)
        save_path = f"save/{folder}/{folder}_{seed}"

        train(model, optimizer, scheduler, EPOCHS, save_path)