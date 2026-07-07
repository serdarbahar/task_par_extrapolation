import os
import sys
import json
import time
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LambdaLR
from tqdm import tqdm

from . import model_perfect_paired_film as dual_enc_dec_cnmp
from . import validate_model

def run_training(**kwargs):
    # Extract arguments directly from kwargs
    obs_max = int(kwargs.get("obs_max", 10))
    paux_prob = float(kwargs.get("paux", 0.20))
    folder = kwargs.get("data_folder", "1/")
    run_id = kwargs.get("run_id", 1)
    encoder_hidden_dims = kwargs.get("encoder_hidden_dims", [256, 256, 256, 256])
    decoder_hidden_dims = kwargs.get("decoder_hidden_dims", [256, 256, 256, 256])
    learned_param_dim = kwargs.get("learned_param_dim", 64)
    task_mlp_num_layers = kwargs.get("task_mlp_num_layers", 2)
    lr = kwargs.get("lr", 1e-3)
    min_lr = kwargs.get("min_lr", 1e-6)
    wd = kwargs.get("wd", 1e-2)

    # 1. Create a distinct, timestamped directory for this specific run
    timestamp = str(int(time.time()))
    folder_clean = folder.replace('/', '') # Clean trailing slashes for the folder name
    run_dir = f"runs/{folder_clean}_run{run_id}_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # 2. Save the kwargs used for this run
    with open(os.path.join(run_dir, "kwargs.json"), "w") as f:
        json.dump(kwargs, f, indent=4)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "data")

    Y1_Paired = torch.tensor(
        np.load(data_path + "/perfect_paired/forward_perfect_paired_data.npy"),
        dtype=torch.float32,
    )
    Y2_Paired = torch.tensor(
        np.load(data_path + "/perfect_paired/inverse_perfect_paired_data.npy"),
        dtype=torch.float32,
    )

    Y1_Extra = torch.tensor(
        np.load(data_path + "/" + folder + "forward_extra_data.npy"),
        dtype=torch.float32,
    )
    Y2_Extra = torch.tensor(
        np.load(data_path + "/" + folder + "inverse_extra_data.npy"),
        dtype=torch.float32,
    )

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)

    CI = torch.tensor(np.load(data_path+ "/"+ folder+ "perfect_paired/context_pretrained_features_lower_train_dim75.npy"),
        dtype=torch.float32,)
    C1_Paired = torch.tensor(np.load(data_path + "/perfect_paired/context_perfect_paired_data.npy"),
        dtype=torch.float32,)[:, [0]]
    C1_Extra = torch.tensor(np.load(data_path + "/" + folder + "context_extra_data.npy"),
        dtype=torch.float32,)[:, [0]]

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

    OBS_MAX = obs_max
    d_N = num_demo

    validation_indices = [66, 76]#70, 74, 76]

    demo_data = [X1, X2, Y1, Y2, C]

    def train(model, optimizer, scheduler, EPOCHS, run_dir, unpaired_traj=True):
        original_stdout = sys.stdout

        # 3. Save logs to the distinct run directory
        log_file = open(os.path.join(run_dir, "training.log"), "w")
        sys.stdout = log_file
        
        errors = []
        losses = []

        try:
            for i in tqdm(range(EPOCHS)):
                extra_pass = False
                if unpaired_traj:
                    p = np.random.random_sample()
                    if p < paux_prob:
                        extra_pass = True

                obs, params, mask, x_tar, y_tar_f, y_tar_i, extra_pass = (
                    dual_enc_dec_cnmp.get_training_sample(
                        extra_pass,
                        validation_indices,
                        valid_inverses,
                        demo_data,
                        OBS_MAX,
                        d_N,
                        d_x,
                        d_y1,
                        d_y2,
                        d_param,
                        time_len,
                    )
                )
                optimizer.zero_grad()
                output, L_F, L_I, extra_pass = model(
                    obs, params, mask, x_tar, extra_pass
                )

                loss = dual_enc_dec_cnmp.loss(
                    output, y_tar_f, y_tar_i, d_y1, d_y2, extra_pass
                )
                loss.backward()

                optimizer.step()
                scheduler.step()

                if i > 0 and i % 100 == 0:
                    epoch_val_error = validate_model.val_only_extra(
                        model, validation_indices, i, demo_data, d_x, d_y1, d_y2
                    )
                    errors.append(epoch_val_error)
                    losses.append(loss.item())

                    if min(errors) == errors[-1]:
                        tqdm.write(
                            f"Run ID: {run_id}, Saved model epoch {i}, Train loss: {loss.item():6f}, Validation error: {epoch_val_error:6f}"
                        )
                        # 4. Save model to the distinct run directory
                        torch.save(
                            model.state_dict(),
                            os.path.join(run_dir, "perfect_paired.pth"),
                        )
        finally:
            sys.stdout = original_stdout
            log_file.close()
            
            # 5. Save losses and errors arrays to the distinct run directory at the end
            np.save(os.path.join(run_dir, "losses.npy"), np.array(losses))
            np.save(os.path.join(run_dir, "errors.npy"), np.array(errors))

        return errors, losses

    EPOCHS = 80_000

    LR = lr
    MIN_LR = min_lr
    WEIGHT_DECAY = wd

    model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param,
        encoder_hidden_dims=encoder_hidden_dims,
        decoder_hidden_dims=decoder_hidden_dims,
        learned_param_dim=learned_param_dim,
        task_mlp_num_layers=task_mlp_num_layers,
    )

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    #scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 40000 else 5e-1)
    train(model, optimizer, scheduler, EPOCHS, run_dir, unpaired_traj=True)

    return model


if __name__ == "__main__":

    import argparse
    # get data folder and run id from command line arguments
    parser = argparse.ArgumentParser(description="training")
    parser.add_argument("--data_folder", type=str, default="1/")
    parser.add_argument("--run_id", type=int, default=1)
    
    kwargs = {
        "obs_max": 10,
        "paux": 0.20,
        "encoder_hidden_dims": [64, 64, 128, 256],
        "decoder_hidden_dims": [512, 256, 256, 128, 128],
        "learned_param_dim": 64,
        "task_mlp_num_layers": 2,
        "lr": 1e-3,
        "min_lr": 1e-6,
        "wd": 1e-2,
        "data_folder": parser.parse_args().data_folder,
        "run_id": parser.parse_args().run_id,
    }

    run_training(**kwargs)