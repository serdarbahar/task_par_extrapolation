import os
import numpy as np
import torch
import torch.optim as optim
from torch import nn
import wandb

import dual_enc_dec_cnmp
import utils                # noqa: F401  (kept for parity with the notebook)
import validate_model
import model_predict
import loss_utils           # noqa: F401  (kept for parity with the notebook)
from tqdm import tqdm
from preprocess import denormalize
import argparse

# ---------------------------------------------------------------------------
# Fixed settings (NOT swept — these were "training dynamics", left out of scope)
# ---------------------------------------------------------------------------
EPOCHS = 15_000
OBS_MAX = 10
AUX_PASS_PROB = 0.15          # the hardcoded `p < 0.15` aux-pass probability
N_VALIDATION = 3              # how many PAIR demos to hold out for validation
SAVE_DIR = "save"


# ===========================================================================
# Dataset generator: PAIR / FORWARD / NONE
# ---------------------------------------------------------------------------
# A demonstration's availability is described by a DemoKind. The three-way
# scheme generalizes the old binary `valid_inverses`:
#     old [True]*36 + [False]*18   ==   [36 * PAIR, 18 * FORWARD]
# A `count * KIND` expression expands to a list, so a whole dataset is written
# as a run-length list, e.g. the 6-glass extrapolation setup (5 paired glasses,
# then a 6th glass with only its first & last positions visible as forward-only):
#     [45 * PAIR, 1 * FORWARD, 7 * NONE, 1 * FORWARD]
# ===========================================================================
class DemoKind:
    """One demonstration-availability mode used by build_dataset_spec()."""
    def __init__(self, name, has_forward, has_inverse):
        self.name = name
        self.has_forward = has_forward
        self.has_inverse = has_inverse

    def __mul__(self, count):       # PAIR * 45
        return [self] * int(count)

    def __rmul__(self, count):      # 45 * PAIR
        return [self] * int(count)

    def __repr__(self):
        return self.name


PAIR    = DemoKind("pair",    has_forward=True,  has_inverse=True)   # forward + inverse shown
FORWARD = DemoKind("forward", has_forward=True,  has_inverse=False)  # forward only (auxiliary)
NONE    = DemoKind("none",    has_forward=False, has_inverse=False)  # completely hidden

_KIND_BY_NAME = {
    "pair": PAIR, "p": PAIR,
    "forward": FORWARD, "f": FORWARD, "fwd": FORWARD,
    "none": NONE, "n": NONE, "hidden": NONE,
}

# Default composition. EDIT THIS (or pass `dataset_config` via wandb) to change
# the experiment. This default is the 6-glass extrapolation example above.
# The original paper-equivalent split is: [36 * PAIR, 18 * FORWARD].
DATASET_CONFIG = [45 * PAIR, 1 * FORWARD, 7 * NONE, 1 * FORWARD]


def parse_dataset_config(s):
    """Parse a string like '45*pair, 1*forward, 7*none, 1*forward' into a config list."""
    config = []
    for token in str(s).split(","):
        token = token.strip()
        if not token:
            continue
        count_str, _, kind_str = token.partition("*")
        kind = _KIND_BY_NAME[kind_str.strip().lower()]
        config.append(int(count_str.strip()) * kind)
    return config


def build_dataset_spec(config, num_demo):
    """Expand a run-length config into per-demo masks and index lists.

    Returns a dict with:
        kinds            : list[DemoKind] of length num_demo
        visible          : list[bool] — demo participates in training at all
        valid_inverses   : list[bool] — demo has an inverse (PAIR only)
        pair_indices / forward_indices / none_indices : grouped indices
        held_out_indices : FORWARD + NONE, sorted — the extrapolation eval set
    """
    kinds = []
    for seg in config:
        if isinstance(seg, DemoKind):
            kinds.append(seg)          # allow a bare KIND meaning 1 * KIND
        else:
            kinds.extend(seg)
    if len(kinds) != num_demo:
        raise ValueError(
            f"dataset config covers {len(kinds)} demos but the data has {num_demo}. "
            f"Adjust the counts so they sum to {num_demo}."
        )

    visible        = [k.has_forward or k.has_inverse for k in kinds]
    valid_inverses = [k.has_inverse for k in kinds]

    pair_idx    = [i for i, k in enumerate(kinds) if k is PAIR]
    forward_idx = [i for i, k in enumerate(kinds) if k is FORWARD]
    none_idx    = [i for i, k in enumerate(kinds) if k is NONE]
    held_out    = sorted(forward_idx + none_idx)   # inverse never shown -> extrapolation targets

    return {
        "kinds": kinds,
        "visible": visible,
        "valid_inverses": valid_inverses,
        "pair_indices": pair_idx,
        "forward_indices": forward_idx,
        "none_indices": none_idx,
        "held_out_indices": held_out,
    }


def choose_validation_indices(spec, n=N_VALIDATION):
    """Pick a few PAIR demos (which have inverse ground truth) for validation,
    spread evenly across the paired set. Nothing fancy — just deterministic."""
    pair = spec["pair_indices"]
    if len(pair) <= n:
        return list(pair)
    step = len(pair) / (n + 1)
    return sorted({pair[int(step * (k + 1))] for k in range(n)})


def check_batch_feasibility(spec, validation_indices, batch_size):
    """multinomial(replacement=False) needs >= batch_size nonzero entries per
    pass. Fail loudly here rather than mid-training."""
    vset = set(validation_indices)
    paired_pool = [i for i in spec["pair_indices"] if i not in vset]
    if len(paired_pool) < batch_size:
        raise ValueError(
            f"Paired pass can draw from only {len(paired_pool)} demos but "
            f"batch_size={batch_size}. Add more PAIR demos or reduce the batch size."
        )
    visible_pool = [i for i, v in enumerate(spec["visible"]) if v and i not in vset]
    if len(visible_pool) < batch_size:
        raise ValueError(
            f"Auxiliary pass can draw from only {len(visible_pool)} visible demos "
            f"but batch_size={batch_size}. Reduce NONE demos or the batch size."
        )


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
def get_device():
    return torch.device(os.environ.get(
        "DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    ))


# ---------------------------------------------------------------------------
# Data loading (lifted verbatim from the notebook's first cells).
# NOTE: `valid_inverses` is no longer produced here — demo composition is now
# defined by the dataset generator above and resolved in main().
# ---------------------------------------------------------------------------
def get_context(data_index, IMG, POS):
    # IMG: (6, 1600), POS: (9, 1)
    img_context = IMG[data_index // 9]   # (1600,)
    pos_context = POS[data_index % 9]    # (1,)
    return img_context, pos_context


def load_data():
    Y1_ = torch.tensor(np.load("pre_data/forward_data.npy"), dtype=torch.float32)
    Y2_ = torch.tensor(np.load("pre_data/inverse_data.npy"), dtype=torch.float32)
    IMG = torch.tensor(np.load("pre_data/image_data.npy"), dtype=torch.float32)
    POS = torch.tensor(np.load("pre_data/pos_data.npy"), dtype=torch.float32)
    IMG /= 255.0
    IMG = IMG.flatten(start_dim=1)

    Y1 = torch.zeros((Y1_.shape[0], Y1_.shape[1], Y1_.shape[2] + 1))
    Y2 = torch.zeros((Y2_.shape[0], Y2_.shape[1], Y2_.shape[2] + 1))
    Y1[:, :, :Y1_.shape[2]] = Y1_
    Y2[:, :, :Y2_.shape[2]] = Y2_
    for i in range(Y1.shape[0]):
        for j in range(Y1.shape[1]):
            Y1[i][j][-1] = get_context(i, IMG, POS)[1]  # pos context
            Y2[i][j][-1] = get_context(i, IMG, POS)[1]  # pos context

    num_demo = Y1.shape[0]
    time_len = Y1.shape[1]

    X1 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)
    X2 = torch.linspace(0, 1, time_len).repeat(num_demo, 1).reshape(num_demo, -1, 1)

    d_x = 1
    d_param = 40 * 40
    d_y1 = Y1.shape[2]
    d_y2 = Y2.shape[2]

    meta = np.load("pre_data/metadata.npy", allow_pickle=True).item()
    norm = meta["normalization"]

    demo_data = [X1, X2, Y1, Y2, IMG, POS]
    dims = (d_x, d_y1, d_y2, d_param)
    return demo_data, dims, num_demo, time_len, norm


# ---------------------------------------------------------------------------
# Build the DualEncoderDecoder config dict from the flat wandb config.
# ---------------------------------------------------------------------------
def build_model_config(cfg):
    encoder_dims = [int(cfg.encoder_width)] * int(cfg.encoder_depth)
    decoder_hidden_dims = [int(cfg.decoder_width)] * int(cfg.decoder_depth)
    conv_dims = [int(x) for x in str(cfg.conv_dims).split(",")]
    dropout_p = [float(cfg.dropout_0), float(cfg.dropout_1)]

    config = {
        "learning_rate": float(cfg.learning_rate),
        "weight_decay": float(cfg.weight_decay),
        "dropout_p": dropout_p,
        "activation_cls": nn.ReLU,            # fixed, not swept
        "conv_dims": conv_dims,
        "encoder_dims": encoder_dims,
        "decoder_hidden_dims": decoder_hidden_dims,
        "learned_param_dim": int(cfg.learned_param_dim),
    }

    wandb.config.update(
        {
            "encoder_dims": encoder_dims,
            "decoder_hidden_dims": decoder_hidden_dims,
            "conv_dims_list": conv_dims,
            "dropout_p": dropout_p,
        },
        allow_val_change=True,
    )
    return config


# ---------------------------------------------------------------------------
# Training loop. Now threads `visible`, `valid_inverses` and `validation_indices`
# explicitly instead of reading module-level globals.
# ---------------------------------------------------------------------------
def train_model(model, device, optimizer, demo_data, dims, visible, valid_inverses,
                validation_indices, d_N, time_len, ckpt_path):
    d_x, d_y1, d_y2, d_param = dims
    best_val = float("inf")
    unpaired_traj = True

    for i in tqdm(range(EPOCHS)):
        extra_pass = False
        if unpaired_traj:
            if np.random.random_sample() < AUX_PASS_PROB:
                extra_pass = True

        obs, params, mask, x_tar, y_tar_f, y_tar_i, extra_pass = model.get_training_sample(
            extra_pass, validation_indices, visible, valid_inverses, demo_data,
            OBS_MAX, d_N, d_x, d_y1, d_y2, d_param, time_len,
        )

        optimizer.zero_grad()
        output, L_F, L_I, extra_pass = model(obs, params, mask, x_tar, extra_pass)
        loss = dual_enc_dec_cnmp.loss(
            output, y_tar_f, y_tar_i, d_y1, d_y2, d_param,
            L_F.squeeze(1), L_I.squeeze(1), extra_pass,
        )
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            val = validate_model.val(model, device, validation_indices, i, demo_data, d_x, d_y1, d_y2, d_param)
            val_item = val.item() if torch.is_tensor(val) else float(val)
            wandb.log({"step": i, "train_loss": loss.item(), "val_loss": val_item})
            if val_item < best_val:
                best_val = val_item
                torch.save(model.state_dict(), ckpt_path)

    return best_val


# ---------------------------------------------------------------------------
# Evaluation: reload best checkpoint with the SAME config used to train it,
# then compute inverse-task RMSE over the held-out (extrapolation) demos.
# Also returns a per-kind breakdown (forward-only vs fully-hidden 'none').
# ---------------------------------------------------------------------------
def evaluate_mean_rmse(config, dims, demo_data, time_len, norm, ckpt_path, device,
                       eval_indices, kinds=None):
    d_x, d_y1, d_y2, d_param = dims
    _, _, _, Y2, IMG, _ = demo_data

    best_model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param, **config).to(device)
    best_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    best_model.eval()

    rmses = []
    by_kind = {}
    for idx in eval_indices:
        position = Y2[idx, 0, :]
        condition = [[[0.0], position]]
        image = IMG[idx // 9].reshape(1, -1)  # (1, 1600)

        traj_mean, _ = model_predict.predict_inverse(best_model, device, time_len, image, condition, 1, 8, 8)
        ground_truth = Y2[idx, :, :d_y2 - 1]

        pred_raw = denormalize(traj_mean, norm)     # (T, 7)
        gt_raw = denormalize(ground_truth, norm)    # (T, 7)

        rmse = float(np.sqrt(np.mean((pred_raw - gt_raw) ** 2)))
        rmses.append(rmse)
        if kinds is not None:
            by_kind.setdefault(kinds[idx].name, []).append(rmse)

    if not rmses:
        # No held-out demos (e.g. an all-PAIR config) — nothing to extrapolate to.
        return float("nan"), float("nan"), {}

    per_kind = {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in by_kind.items()}
    return float(np.mean(rmses)), float(np.std(rmses)), per_kind


# ---------------------------------------------------------------------------
# Sweep run
# ---------------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser(description="Train DualEncoderDecoder under a wandb sweep config.")
    parser.add_argument("--config", type=str, help="Path to the sweep config YAML file.", required=True)
    parser.add_argument("--run_name", type=str, help="Name for the wandb run.", required=True)
    args = parser.parse_args()

    wandb.init(config=args.config, name=args.run_name)
    cfg = wandb.config

    device = get_device()
    wandb.config.update({"device": str(device)}, allow_val_change=True)

    demo_data, dims, num_demo, time_len, norm = load_data()
    demo_data = [t.to(device) for t in demo_data]   # X1, X2, Y1, Y2, IMG, POS
    d_x, d_y1, d_y2, d_param = dims

    # ---- Resolve dataset composition --------------------------------------
    config_src = getattr(cfg, "dataset_config", None)
    dataset_config = parse_dataset_config(config_src) if config_src else DATASET_CONFIG
    spec = build_dataset_spec(dataset_config, num_demo)
    validation_indices = choose_validation_indices(spec, n=N_VALIDATION)
    eval_indices = spec["held_out_indices"]

    visible = spec["visible"]
    valid_inverses = spec["valid_inverses"]

    config = build_model_config(cfg)

    model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param, **config).to(device)
    check_batch_feasibility(spec, validation_indices, model.batch_size)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    # Record the resolved composition for traceability.
    wandb.config.update(
        {
            "dataset_kinds": [k.name for k in spec["kinds"]],
            "pair_indices": spec["pair_indices"],
            "forward_indices": spec["forward_indices"],
            "none_indices": spec["none_indices"],
            "validation_indices": validation_indices,
            "eval_indices": eval_indices,
        },
        allow_val_change=True,
    )

    os.makedirs(SAVE_DIR, exist_ok=True)
    ckpt_path = os.path.join(SAVE_DIR, f"best_model_{wandb.run.name}.pth") # type: ignore

    best_val = train_model(
        model, device, optimizer, demo_data, dims,
        visible, valid_inverses, validation_indices, num_demo, time_len, ckpt_path,
    )


    mean_rmse, std_rmse, per_kind = evaluate_mean_rmse(
        config, dims, demo_data, time_len, norm, ckpt_path, device,
        eval_indices, spec["kinds"],
    )

    log = {
        "mean_inverse_rmse": mean_rmse,
        "std_inverse_rmse": std_rmse,
        "best_val_loss": best_val,
    }
    for kname, (m, s, n) in per_kind.items():
        log[f"{kname}_inverse_rmse"] = m
        log[f"{kname}_inverse_rmse_std"] = s
        log[f"{kname}_count"] = n
    wandb.log(log)

    # Make sure the optimized metric is in the run summary for the sweep.
    wandb.summary["mean_inverse_rmse"] = mean_rmse

    breakdown = "  ".join(f"{k}={m:.4f}({n})" for k, (m, s, n) in per_kind.items())
    print(f"mean RMSE = {mean_rmse:.4f} ± {std_rmse:.4f} deg   [{breakdown}]")


if __name__ == "__main__":
    main()