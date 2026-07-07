import os
import sys
import copy
import json
import time
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LambdaLR
from tqdm import tqdm
from collections import deque

from . import model_perfect_paired as dual_enc_dec_cnmp
from . import validate_model_v1 as validate_model


# =============================================================================
# Exponential Moving Average of model weights
# =============================================================================

class EMA:
    """
    Maintains an EMA copy of a model's parameters. The EMA model is what
    should be used for validation and saved as the deliverable; the live
    training model has high-frequency noise that hurts both selection and
    final performance.

    During the first `warmup_steps` updates, the EMA copy simply tracks the
    live model exactly. This avoids the EMA copy being a noisy average of
    the chaotic early training trajectory.
    """
    def __init__(self, model, decay=0.999, warmup_steps=2000):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.step = 0

    @torch.no_grad()
    def update(self, source_model):
        self.step += 1
        if self.step < self.warmup_steps:
            for ema_p, src_p in zip(self.model.parameters(), source_model.parameters()):
                ema_p.data.copy_(src_p.data)
        else:
            for ema_p, src_p in zip(self.model.parameters(), source_model.parameters()):
                ema_p.data.mul_(self.decay).add_(src_p.data, alpha=1 - self.decay)

    def state_dict(self):
        return self.model.state_dict()


# =============================================================================
# Training entry point
# =============================================================================

def run_training(**kwargs):
    # --- Original hyperparameters ---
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

    # --- NEW: selection-mechanism hyperparameters ---
    ema_decay = float(kwargs.get("ema_decay", 0.999))
    ema_warmup_steps = int(kwargs.get("ema_warmup_steps", 2000))
    val_num_seeds = int(kwargs.get("val_num_seeds", 16))
    val_obs_max = int(kwargs.get("val_obs_max", 15))
    val_obs_min = int(kwargs.get("val_obs_min", 1))
    rolling_window = int(kwargs.get("rolling_window", 10))
    top_k = int(kwargs.get("top_k", 5))
    channel_a_weight = float(kwargs.get("channel_a_weight", 0.7))
    val_interval = int(kwargs.get("val_interval", 100))

    # --- Run directory ---
    timestamp = str(int(time.time()))
    folder_clean = folder.replace('/', '')
    run_dir = f"runs/{folder_clean}_run{run_id}_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    topk_dir = os.path.join(run_dir, "topk")
    os.makedirs(topk_dir, exist_ok=True)

    with open(os.path.join(run_dir, "kwargs.json"), "w") as f:
        json.dump(kwargs, f, indent=4)

    # --- Data loading (unchanged) ---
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

    CI = torch.tensor(
        np.load(data_path + "/" + folder + "perfect_paired/context_pretrained_features_lower_train_dim75.npy"),
        dtype=torch.float32,
    )
    C1_Paired = torch.tensor(
        np.load(data_path + "/perfect_paired/context_perfect_paired_data.npy"),
        dtype=torch.float32,
    )[:, [0]]
    C1_Extra = torch.tensor(
        np.load(data_path + "/" + folder + "context_extra_data.npy"),
        dtype=torch.float32,
    )[:, [0]]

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

    # --- NEW: split validation indices into paired + auxiliary channels ---
    # Paired held-out (from indices 0-59, which have valid inverses).
    # These are used for Channel A (the cross-modal inverse-prediction test).
    paired_val_indices = list(kwargs.get(
        "paired_val_indices",
        [5, 15, 25, 35, 45, 55],
    ))

    # Auxiliary held-out (from indices 60-79, no valid inverses).
    # These are used for Channel B (the OOD forward prediction test).
    aux_val_indices = list(kwargs.get(
        "aux_val_indices",
        [62, 66, 70, 74, 76, 78],
    ))

    # Combined list is what gets excluded from training sampling
    # (the existing mechanism in get_training_sample).
    validation_indices = paired_val_indices + aux_val_indices

    demo_data = [X1, X2, Y1, Y2, C]

    def train(model, optimizer, scheduler, EPOCHS, run_dir, unpaired_traj=True):
        original_stdout = sys.stdout
        log_file = open(os.path.join(run_dir, "training.log"), "w")
        sys.stdout = log_file

        # --- EMA model used for ALL validation and saved checkpoints ---
        ema = EMA(model, decay=ema_decay, warmup_steps=ema_warmup_steps)

        # --- Tracking buffers ---
        losses = []
        channel_a_history = []
        channel_b_history = []
        composite_history = []
        smoothed_history = []
        step_history = []
        rolling_buffer = deque(maxlen=rolling_window)

        # Top-K registry: list of dicts so we can save it to JSON at the end.
        # checkpoint_buffer is a parallel sorted list of (smoothed, path, step)
        # tuples that we use to find the worst one to evict.
        checkpoint_buffer = []  # sorted ascending by smoothed (best first)

        best_path_primary = os.path.join(run_dir, "perfect_paired.pth")
        best_ema_path = os.path.join(run_dir, "perfect_paired_ema_best.pth")

        try:
            for i in tqdm(range(EPOCHS)):
                # ----- training step (unchanged) -----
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
                output, L_F, L_I, extra_pass = model(obs, params, mask, x_tar, extra_pass)

                loss = dual_enc_dec_cnmp.loss(
                    output, y_tar_f, y_tar_i, d_y1, d_y2, extra_pass
                )
                loss.backward()
                optimizer.step()
                scheduler.step()

                # ----- EMA update on every step -----
                ema.update(model)

                # ----- validation + selection -----
                if i > 0 and i % val_interval == 0:
                    # Validate the EMA model, not the live one
                    channel_a, channel_b = validate_model.val_dual_channel(
                        ema.model,
                        paired_val_indices,
                        aux_val_indices,
                        i,
                        demo_data,
                        d_x, d_y1, d_y2,
                        time_len=time_len,
                        num_seeds=val_num_seeds,
                        obs_min=val_obs_min,
                        obs_max=val_obs_max,
                    )

                    composite = (
                        channel_a_weight * channel_a
                        + (1.0 - channel_a_weight) * channel_b
                    )

                    rolling_buffer.append(composite)
                    smoothed = float(np.mean(rolling_buffer))

                    channel_a_history.append(channel_a)
                    channel_b_history.append(channel_b)
                    composite_history.append(composite)
                    smoothed_history.append(smoothed)
                    step_history.append(i)
                    losses.append(loss.item())

                    # Wait until rolling buffer is full before doing selection,
                    # otherwise the first few smoothed values are biased toward
                    # the noisy early training regime.
                    if len(rolling_buffer) < rolling_window:
                        continue

                    # ----- Top-K logic -----
                    if len(checkpoint_buffer) < top_k:
                        ckpt_path = os.path.join(topk_dir, f"step_{i}.pth")
                        torch.save(ema.state_dict(), ckpt_path)
                        checkpoint_buffer.append(
                            (smoothed, ckpt_path, i, composite, channel_a, channel_b)
                        )
                        checkpoint_buffer.sort(key=lambda x: x[0])
                    else:
                        worst_smoothed = checkpoint_buffer[-1][0]
                        if smoothed < worst_smoothed:
                            worst_path = checkpoint_buffer[-1][1]
                            if os.path.exists(worst_path):
                                os.remove(worst_path)
                            checkpoint_buffer.pop()

                            ckpt_path = os.path.join(topk_dir, f"step_{i}.pth")
                            torch.save(ema.state_dict(), ckpt_path)
                            checkpoint_buffer.append(
                                (smoothed, ckpt_path, i, composite, channel_a, channel_b)
                            )
                            checkpoint_buffer.sort(key=lambda x: x[0])

                    # If this step is the new top-1, also write the primary
                    # checkpoint files (backward compat + convenience).
                    if checkpoint_buffer[0][2] == i:
                        torch.save(ema.state_dict(), best_path_primary)
                        torch.save(ema.state_dict(), best_ema_path)
                        tqdm.write(
                            f"Run {run_id} | Step {i:>6d} | NEW BEST | "
                            f"smoothed={smoothed:.6f} composite={composite:.6f} "
                            f"A(paired-inv)={channel_a:.6f} B(aux-fwd)={channel_b:.6f} "
                            f"train_loss={loss.item():.6f}"
                        )
        finally:
            sys.stdout = original_stdout
            log_file.close()

            # All metrics, for post-hoc analysis / plotting
            np.save(os.path.join(run_dir, "losses.npy"), np.array(losses))
            np.save(os.path.join(run_dir, "errors.npy"), np.array(composite_history))  # backward-compat
            np.save(os.path.join(run_dir, "channel_a_errors.npy"), np.array(channel_a_history))
            np.save(os.path.join(run_dir, "channel_b_errors.npy"), np.array(channel_b_history))
            np.save(os.path.join(run_dir, "composite_errors.npy"), np.array(composite_history))
            np.save(os.path.join(run_dir, "smoothed_errors.npy"), np.array(smoothed_history))
            np.save(os.path.join(run_dir, "steps.npy"), np.array(step_history))

            # End-of-run snapshots
            torch.save(model.state_dict(), os.path.join(run_dir, "final_raw.pth"))
            torch.save(ema.state_dict(), os.path.join(run_dir, "final_ema.pth"))

            # Top-K registry
            topk_registry = [
                {
                    "rank": rank + 1,
                    "step": int(step),
                    "smoothed": float(sm),
                    "composite": float(comp),
                    "channel_a_paired_inverse": float(a),
                    "channel_b_aux_forward": float(b),
                    "path": path,
                }
                for rank, (sm, path, step, comp, a, b) in enumerate(
                    sorted(checkpoint_buffer, key=lambda x: x[0])
                )
            ]
            with open(os.path.join(run_dir, "topk_registry.json"), "w") as f:
                json.dump(topk_registry, f, indent=2)

        return composite_history, losses

    EPOCHS = 50_000
    LR = lr
    WEIGHT_DECAY = wd

    model = dual_enc_dec_cnmp.DualEncoderDecoder(
        d_x, d_y1, d_y2, d_param,
        encoder_hidden_dims=encoder_hidden_dims,
        decoder_hidden_dims=decoder_hidden_dims,
        learned_param_dim=learned_param_dim,
        task_mlp_num_layers=task_mlp_num_layers,
    )

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Kept as-is per the focus on selection mechanism. Note this is a no-op:
    # the threshold (80_000) is above EPOCHS (70_000), so LR stays constant.
    # Consider switching to CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR).
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0 if epoch < 50000 else 5e-1)

    train(model, optimizer, scheduler, EPOCHS, run_dir, unpaired_traj=True)

    return model

if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="training")
    parser.add_argument("--data_folder", type=str, default="1/")
    parser.add_argument("--run_id", type=int, default=1)

    kwargs = {
        "obs_max": 10,
        "paux": 0.05,
        "encoder_hidden_dims": [64, 64, 128, 256],
        "decoder_hidden_dims": [512, 256, 256, 128, 128],
        "learned_param_dim": 64,
        "task_mlp_num_layers": 2,
        "lr": 1e-3,
        "min_lr": 1e-6,
        "wd": 1e-2,
        #### ---- NEW selection-mechanism hyperparameters (optional) ----
        "ema_decay": 0.999,          # higher = smoother, slower to track
        "ema_warmup_steps": 2000,    # EMA tracks raw model exactly during warmup
        "val_num_seeds": 16,         # observation samples averaged per trajectory per val call
        "val_obs_min": 1,            # min observation count during validation
        "val_obs_max": 15,           # max observation count during validation
        "rolling_window": 10,        # smoothing window for selection metric
        "top_k": 5,                  # number of top checkpoints to retain
        "channel_a_weight": 0.8,     # weight on paired-inverse vs auxiliary-forward
        "val_interval": 100,         # validate every N steps (matches original)
        "paired_val_indices": [5, 25, 35, 55],
        "aux_val_indices":    [62, 76],

        "data_folder": parser.parse_args().data_folder,
        "run_id": parser.parse_args().run_id,
    }

    run_training(**kwargs)
