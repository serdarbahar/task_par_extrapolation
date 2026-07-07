import os
import json
import argparse

import numpy as np
import torch
from torch import nn

import dual_enc_dec_cnmp
import model_predict

# Reuse the EXACT data pipeline + denormalization from training so generated
# trajectories and RMSEs are directly comparable to the sweep's metric.
from train import load_data
from preprocess import denormalize


N_RACKS = 9
N_JOINTS = 7
META_DEFAULT = "pre_data/metadata.npy"
OUT_DIR_DEFAULT = "pred_data"

# activation_cls is a class, not JSON-serializable — map names <-> classes.
ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "elu": nn.ELU,
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "silu": nn.SiLU,
}

# Only used with --use-default-config. These values are PLACEHOLDERS: replace
# them with the architecture you actually trained, or (better) pass --config.
DEFAULT_CONFIG = {
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "dropout_p": [0.3, 0.2],
    "activation_cls": "relu",
    "conv_dims": [8, 16, 32],
    "encoder_dims": [256, 256, 256],
    "decoder_hidden_dims": [256, 256, 256],
    "learned_param_dim": 64,
}

# Extra positional args to predict_inverse, kept identical to train.py's
# evaluate_mean_rmse call: predict_inverse(model, device, time_len, image, condition, 1, 8, 8)
DEFAULT_PRED_ARGS = (1, 8, 8)


# ---------------------------------------------------------------------------
# Config / checkpoint handling  (unchanged from the original infer.py)
# ---------------------------------------------------------------------------
def resolve_activation(cfg):
    """Convert an 'activation_cls' string into the actual nn class (in place)."""
    act = cfg.get("activation_cls", nn.ReLU)
    if isinstance(act, str):
        key = act.lower()
        if key not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{act}'. Known: {list(ACTIVATIONS)}")
        cfg["activation_cls"] = ACTIVATIONS[key]
    return cfg


def load_checkpoint(ckpt_path, device):
    """Return (state_dict, embedded_config_or_None)."""
    obj = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:        # rich checkpoint
        return obj["state_dict"], obj.get("config")
    return obj, None                                         # bare state_dict


def resolve_config(ckpt_config, config_path, use_default):
    """Pick the architecture config from the available sources."""
    if ckpt_config is not None:
        print("[config] using config embedded in checkpoint")
        return resolve_activation(dict(ckpt_config))
    if config_path is not None:
        with open(config_path) as f:
            cfg = json.load(f)
        print(f"[config] using {config_path}")
        return resolve_activation(cfg)
    if use_default:
        print("[config] WARNING: using DEFAULT_CONFIG placeholder — this must match "
              "the trained checkpoint or loading will fail/mismatch.")
        return resolve_activation(dict(DEFAULT_CONFIG))
    raise SystemExit(
        "No architecture config available.\n"
        "  Provide one of:\n"
        "    --config save/config.json     (the expanded config used to train)\n"
        "    --use-default-config          (after editing DEFAULT_CONFIG in this file)\n"
        "  or save checkpoints as torch.save({'state_dict': m.state_dict(), 'config': cfg}, path)."
    )


def build_model(config, dims, state_dict, device):
    d_x, d_y1, d_y2, d_param = dims
    model = dual_enc_dec_cnmp.DualEncoderDecoder(d_x, d_y1, d_y2, d_param, **config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Index expansion
# ---------------------------------------------------------------------------
def glasses_to_episodes(glass_inputs, num_demo):
    """1-based glass ids -> sorted list of dicts with episode idx + 1-based name parts."""
    episodes = []
    for G in glass_inputs:
        if G < 1:
            raise SystemExit(f"--glass is 1-based (1..6); got {G}")
        g = G - 1
        for r in range(N_RACKS):
            idx = g * N_RACKS + r
            if not (0 <= idx < num_demo):
                raise SystemExit(
                    f"glass {G} -> episode idx {idx} is out of range [0, {num_demo - 1}]"
                )
            episodes.append({
                "episode_idx": idx,
                "glass": G,          # 1-based display
                "rack": r + 1,       # 1-based display
                "name": f"{G}_{r + 1}_i",
            })
    episodes.sort(key=lambda e: e["episode_idx"])
    return episodes


# ---------------------------------------------------------------------------
# Core prediction
# ---------------------------------------------------------------------------
def predict_traj(model, idx, demo_data, dims, gen_len, norm, device, pred_args):
    """Predict one inverse trajectory at `gen_len` query points -> (gen_len, 7) raw deg."""
    d_x, d_y1, d_y2, d_param = dims
    _, _, _, Y2, IMG, _ = demo_data

    position = Y2[idx, 0, :]                        # full d_y2 feature vector at t=0
    condition = [[[0.0], position]]
    image = IMG[idx // 9].reshape(1, -1)            # glass-conditioning image

    traj_mean, traj_std = model_predict.predict_inverse(
        model, device, gen_len, image, condition, *pred_args
    )
    pred_raw = np.asarray(denormalize(traj_mean, norm))   # (gen_len, 7) degrees

    std_arr = None
    if traj_std is not None:
        std_arr = (traj_std.detach().cpu().numpy()
                   if torch.is_tensor(traj_std) else np.asarray(traj_std))
    return pred_raw, std_arr


def compute_rmse(model, idx, demo_data, dims, time_len, norm, device, pred_args):
    """RMSE vs GT in raw degrees, computed at the GT length (matches train.py).

    Returns (rmse_or_None, gt_raw_or_None). A forward-only / auxiliary index has
    no real inverse GT (all ~0) -> returns (None, None).
    """
    d_x, d_y1, d_y2, d_param = dims
    _, _, _, Y2, IMG, _ = demo_data

    gt = Y2[idx, :, :d_y2 - 1]                      # (time_len, 7); last col is gripper, dropped
    gt_arr = gt.detach().cpu().numpy() if torch.is_tensor(gt) else np.asarray(gt)
    if np.allclose(gt_arr, 0.0):
        return None, None

    pred_native, _ = predict_traj(model, idx, demo_data, dims, time_len, norm, device, pred_args)
    gt_raw = np.asarray(denormalize(gt, norm))
    rmse = float(np.sqrt(np.mean((pred_native - gt_raw) ** 2)))
    return rmse, gt_raw


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def save_outputs(out_dir, episodes, gen_len, t1_meta, t2_meta):
    """Write metadata.npy describing the predictions dir for postprocess.py."""
    meta_out = {
        "t1_out": int(t1_meta),
        "t2_out": int(t2_meta),
        "target_len": int(gen_len),    # prediction length == gripper-anchor time-base
        "denormalized": True,          # postprocess must SKIP its own denormalization
        "direction": "i",
        "predictions": [
            {
                "file": f"{e['name']}.npy",
                "name": e["name"],
                "episode_idx": int(e["episode_idx"]),
                "glass": int(e["glass"]),   # 1-based
                "rack": int(e["rack"]),     # 1-based
            }
            for e in episodes
        ],
    }
    np.save(os.path.join(out_dir, "metadata.npy"), meta_out)  # type: ignore
    return meta_out


def plot_one(out_dir, name, pred, gt_raw, rmse):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    Tp = pred.shape[0]
    tp = np.linspace(0, 1, Tp)
    fig, ax = plt.subplots(figsize=(9, 5))
    for j in range(pred.shape[1]):
        line, = ax.plot(tp, pred[:, j], label=f"joint {j} (pred)")
        if gt_raw is not None:
            tg = np.linspace(0, 1, gt_raw.shape[0])
            ax.plot(tg, gt_raw[:, j], "--", color=line.get_color(), alpha=0.6)
    title = name
    if rmse is not None:
        title += f"  RMSE={rmse:.3f} deg"
    ax.set_title(title)
    ax.set_xlabel("normalized time")
    ax.set_ylabel("joint angle (deg)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"{name}.png"), dpi=120)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Generate inverse-task trajectories for whole glasses.")
    p.add_argument("--glass", required=True, nargs="+", type=int,
                   help="1-based glass id(s); each expands to its 9 racks, e.g. 3  or  1 2 3")
    p.add_argument("--ckpt", required=True, help="path to checkpoint (.pth)")
    p.add_argument("--meta", default=META_DEFAULT,
                   help="preprocess metadata.npy (gripper anchors t1_out/t2_out + target_len)")
    p.add_argument("--config", default=None, help="path to JSON architecture config")
    p.add_argument("--use-default-config", action="store_true",
                   help="use the DEFAULT_CONFIG placeholder in this file")
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--out", default=OUT_DIR_DEFAULT, help="predictions output directory")
    p.add_argument("--gen-length", type=int, default=None,
                   help="override prediction length (default: preprocess target_len)")
    p.add_argument("--rmse", action="store_true", help="also report RMSE vs ground truth (debug)")
    p.add_argument("--plot", action="store_true", help="save per-episode trajectory plots")
    p.add_argument("--pred-args", type=int, nargs=3, default=list(DEFAULT_PRED_ARGS),
                   metavar=("A", "B", "C"),
                   help="trailing positional args to predict_inverse (default: 1 8 8)")
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # ---- data + model ----
    demo_data, dims, num_demo, time_len, norm = load_data()
    episodes = glasses_to_episodes(args.glass, num_demo)

    state_dict, ckpt_config = load_checkpoint(args.ckpt, device)
    config = resolve_config(ckpt_config, args.config, args.use_default_config)
    model = build_model(config, dims, state_dict, device)

    # ---- gripper anchors + generation length from preprocess metadata ----
    if not os.path.isfile(args.meta):
        raise SystemExit(
            f"preprocess metadata not found: {args.meta}\n"
            "  postprocess needs the gripper anchors; point --meta at pre_data/metadata.npy."
        )
    pre_meta = np.load(args.meta, allow_pickle=True).item()
    t1_out, t2_out = int(pre_meta["t1_out"]), int(pre_meta["t2_out"])
    target_len = int(pre_meta["target_len"])

    gen_len = args.gen_length or target_len
    if gen_len != target_len:
        # Scale anchors into the new prediction time-base so postprocess stays consistent.
        scale = gen_len / target_len
        t1_meta = max(1, min(int(round(t1_out * scale)), gen_len - 2))
        t2_meta = max(t1_meta + 1, min(int(round(t2_out * scale)), gen_len - 1))
        print(f"[len] gen_length={gen_len} != target_len={target_len}; "
              f"anchors scaled -> t1={t1_meta}, t2={t2_meta}")
    else:
        t1_meta, t2_meta = t1_out, t2_out

    os.makedirs(args.out, exist_ok=True)
    pred_args = tuple(args.pred_args)
    print(f"[model] loaded {args.ckpt} | glasses {args.glass} -> {len(episodes)} predictions "
          f"| gen_len={gen_len} | anchors t1={t1_meta}, t2={t2_meta}\n")

    # ---- generate ----
    summary = {}
    for i, e in enumerate(episodes):
        idx = e["episode_idx"]
        kind = "auxiliary"

        pred_exec, _ = predict_traj(model, idx, demo_data, dims, gen_len, norm, device, pred_args)
        np.save(os.path.join(args.out, f"{e['name']}.npy"), pred_exec.astype(np.float64))

        rmse, gt_raw = (None, None)
        if args.rmse:
            rmse, gt_raw = compute_rmse(model, idx, demo_data, dims, time_len, norm, device, pred_args)
        if args.plot:
            plot_one(args.out, e["name"], pred_exec, gt_raw, rmse)

        summary[e["name"]] = {"episode_idx": idx, "kind": kind, "rmse": rmse}
        rmse_str = f"{rmse:.4f} deg" if rmse is not None else "   n/a   "
        print(f"[{i+1}/{len(episodes)}] {e['name']}.npy  shape={pred_exec.shape}  "
              f"(glass {e['glass']}, rack {e['rack']}, idx {idx}, {kind:<9})  RMSE = {rmse_str}")
        


    # ---- metadata + summary ----
    save_outputs(args.out, episodes, gen_len, t1_meta, t2_meta)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    import pandas as pd
    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(args.out, "summary.csv"), index_label="name")
    



    if args.rmse:
        vals = [s["rmse"] for s in summary.values() if s["rmse"] is not None]
        if vals:
            print(f"\nmean RMSE = {np.mean(vals):.4f} ± {np.std(vals):.4f} deg "
                  f"(over {len(vals)} indices with ground truth)")

    print(f"\nsaved {len(episodes)} predictions + metadata.npy -> {args.out}")
    print(f"next: python postprocess.py --pred-dir {args.out} --out-dir post_data")


if __name__ == "__main__":
    main()