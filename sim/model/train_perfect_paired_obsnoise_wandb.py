import torch
import torch.nn.functional as F
import torch.distributions as D
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import math
import importlib
import wandb
from . import validate_model
from . import model_perfect_paired as dual_enc_dec_cnmp
from . import utils
importlib.reload(dual_enc_dec_cnmp)
importlib.reload(utils)
import os
from tqdm import tqdm
import sys

# --- wandb config ---
WANDB_PROJECT = "task-param-extrapolation-mac"   # change to your project name
WANDB_ENTITY  = "serdarbahar-colors"                          # set to your wandb team/user, or leave None
# --------------------

folders = ["1/", "2/", "3/"]
seeds = [i for i in range(1, 10)]

script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, "data")

for folder in folders:
    for noise_seed in seeds:

        Y1_Paired = torch.tensor(np.load(data_path + f"/perfect_paired_obsnoise{noise_seed}/forward_perfect_paired_data.npy"), dtype=torch.float32)
        Y2_Paired = torch.tensor(np.load(data_path + f"/perfect_paired_obsnoise{noise_seed}/inverse_perfect_paired_data.npy"), dtype=torch.float32)

        Y1_Extra = torch.tensor(np.load(data_path + "/" + folder + f"test_obsnoise{noise_seed}/forward_extra_obsnoise_data.npy"), dtype=torch.float32)
        Y2_Extra = torch.tensor(np.load(data_path + "/" + folder + f"test_obsnoise{noise_seed}/inverse_extra_obsnoise_data.npy"), dtype=torch.float32)

        Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
        Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

        CI = torch.tensor(np.load(data_path + "/" + folder + f"perfect_paired_obsnoise{noise_seed}/context_pretrained_features_lower_train_dim75.npy"), dtype=torch.float32)
        C1_Paired = torch.tensor(np.load(data_path + f"/perfect_paired_obsnoise{noise_seed}/context_perfect_paired_data.npy"), dtype=torch.float32)[:, [0]]
        C1_Extra = torch.tensor(np.load(data_path + "/" + folder + f"test_obsnoise{noise_seed}/context_extra_obsnoise_data.npy"), dtype=torch.float32)[:, [0]]

        C1 = torch.cat((C1_Paired, C1_Extra), dim=0)
        C1 = (C1 - (-0.15)) / (0.30)
        C = torch.cat((C1, CI), dim=-1)

        for dim in range(Y1.shape[2]):
            min_dim = torch.minimum(Y1[:, :, dim].min(), Y2[:, :, dim].min())
            max_dim = torch.maximum(Y1[:, :, dim].max(), Y2[:, :, dim].max())
            Y1[:, :, dim] = (Y1[:, :, dim] - min_dim) / (max_dim - min_dim)
            Y2[:, :, dim] = (Y2[:, :, dim] - min_dim) / (max_dim - min_dim)

        num_demo = Y1.shape[0]
        time_len = Y1.shape[1]

        X1 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)
        X2 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)

        valid_inverses = [True for i in range(60)] + [False for i in range(20)]

        d_x = 1
        d_param = C.shape[1]
        d_y1 = Y1.shape[2]
        d_y2 = Y2.shape[2]

        OBS_MAX = 10
        d_N = num_demo

        # last 20 traj are extra
        # poke: 60-63
        # push: 64-72
        # pick: 73-80
        validation_indices = [66, 70, 74, 76]

        demo_data = [X1, X2, Y1, Y2, C]

        importlib.reload(dual_enc_dec_cnmp)
        importlib.reload(utils)

        def train(model, optimizer, scheduler, EPOCHS, run_id, unpaired_traj=True):
            os.makedirs(f'logs/{folder}run{run_id}', exist_ok=True)
            sys.stdout = open(f'logs/{folder}run{run_id}/perfect_train_v6_log.txt', 'w')
            errors = []
            losses = []
            best_val_error = float('inf')
            best_val_step = -1

            for i in tqdm(range(EPOCHS)):

                extra_pass = False
                if unpaired_traj:
                    p = np.random.random_sample()
                    if p < 0.20:
                        extra_pass = True

                obs, params, mask, x_tar, y_tar_f, y_tar_i, extra_pass = dual_enc_dec_cnmp.get_training_sample(
                    extra_pass, validation_indices,
                    valid_inverses, demo_data, OBS_MAX, d_N, d_x, d_y1, d_y2, d_param, time_len
                )
                optimizer.zero_grad()
                output, L_F, L_I, extra_pass = model(obs, params, mask, x_tar, extra_pass)

                loss = dual_enc_dec_cnmp.loss(
                    output, y_tar_f, y_tar_i, d_y1, d_y2, d_param,
                    L_F.squeeze(1), L_I.squeeze(1), extra_pass
                )
                loss.backward()

                optimizer.step()
                scheduler.step()

                # per-step logging
                wandb.log({
                    "train/loss": loss.item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/extra_pass": int(bool(extra_pass)),
                }, step=i)

                if i > 35000 and i % 100 == 0:
                    epoch_val_error = validate_model.val_only_extra(
                        model, validation_indices, i, demo_data,
                        d_x, d_y1, d_y2
                    )
                    errors.append(epoch_val_error)
                    losses.append(loss.item())

                    val_log = {
                        "val/error": epoch_val_error,
                        "val/train_loss_at_val": loss.item(),
                    }

                    if min(errors) == errors[-1]:
                        best_val_error = epoch_val_error
                        best_val_step = i
                        val_log["val/best_error"] = best_val_error
                        val_log["val/best_step"] = best_val_step

                        tqdm.write(f"Run ID: {run_id}, Saved model epoch {i}, Train loss: {loss.item():6f}, Validation error: {epoch_val_error:6f}")
                        torch.save(model.state_dict(), f'save/{folder}run{run_id}/perfect_paired_obsnoise{noise_seed}.pth')

                    wandb.log(val_log, step=i)

            # final summary metrics
            wandb.run.summary["best_val_error"]   = best_val_error
            wandb.run.summary["best_val_step"]    = best_val_step
            wandb.run.summary["final_train_loss"] = loss.item()

            # save last model
            #torch.save(model.state_dict(), f'save/{folder}run{run_id}/perfect_paired_final_{i}.pth')

            return errors, losses


        from torch.optim.lr_scheduler import LambdaLR

        for run_id in range(1, 3):
            os.makedirs(f'save/{folder}run{run_id}', exist_ok=True)
            errors = []
            losses = []
            errors_with_latent = []

            EPOCHS = 80_000
            learning_rate = 1e-3

            folder_name = folder.rstrip('/')

            wandb.init(
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY,
                name=f"f{folder_name}_seed{noise_seed}_run{run_id}",
                group=f"folder_{folder_name}",
                job_type="train",
                tags=[f"folder_{folder_name}", f"seed_{noise_seed}", f"run_{run_id}", "perfect_paired"],
                config={
                    "folder": folder_name,
                    "noise_seed": noise_seed,
                    "run_id": run_id,
                    "epochs": EPOCHS,
                    "learning_rate": learning_rate,
                    "weight_decay": 1e-2,
                    "optimizer": "Adam",
                    "scheduler": "LambdaLR (1.0 -> 0.5 at 40k)",
                    "obs_max": OBS_MAX,
                    "num_demo": num_demo,
                    "time_len": time_len,
                    "d_x": d_x,
                    "d_param": d_param,
                    "d_y1": d_y1,
                    "d_y2": d_y2,
                    "unpaired_traj": True,
                    "extra_pass_prob": 0.20,
                    "validation_indices": validation_indices,
                },
                reinit=True,
            )

            model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-2)
            scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1 if epoch < 40_000 else 5e-1)

            try:
                train(model, optimizer, scheduler, EPOCHS, run_id, unpaired_traj=True)
            finally:
                sys.stdout = sys.__stdout__   # restore (train() redirected it)
                wandb.finish()