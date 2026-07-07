"""
Preprocessing pipeline for wine glass hang/put-back demonstrations.

Reads raw CSVs from raw_data/raw_demo/, produces fixed-length 200-step
trajectories in pre_data/, with gripper transitions aligned across demos.
Per-joint normalization is applied across the pooled forward + inverse
arrays, and the resulting stats are stored in metadata.npy so that
postprocess.py can denormalize predictions losslessly.

CSV format: columns joint1, joint2, ..., joint7, gripper (binary 0/1)
Filename:   <glass_id>_<rack_id>_<f|i>_smooth.csv
"""

import os
import re
import glob
import numpy as np
import pandas as pd

RAW_DIR = "raw_data/raw_demo"
OUT_DIR = "pre_data"
TARGET_LEN = 200
POST_RELEASE_BUFFER = 10   # frames kept after the final gripper release
N_JOINTS = 7

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
# Per-joint normalization method. Options:
#   "minmax_neg1_pos1" (default) - data-driven min-max to [-1, 1]
#   "minmax_0_1"                 - data-driven min-max to [ 0, 1]
#   "zscore"                     - zero mean, unit std
#   "joint_limits"               - min-max to [-1, 1] using physical
#                                  xArm 7 joint limits below (NOT data-driven)
# Stats for ALL methods are computed and saved, so switching methods later
# does not require re-running preprocess if you keep the saved arrays in raw
# joint space. (Here we save the arrays already-normalized with the chosen
# method, so to switch you'd still re-run, but downstream code can verify.)
NORMALIZATION = "minmax_neg1_pos1"

# xArm 7 joint position limits, used only when NORMALIZATION == "joint_limits".
# Values are in RADIANS. If your CSVs record joint angles in degrees, either
# change NORMALIZATION to a data-driven option or convert these limits to
# degrees (multiply by 180/pi).
JOINT_LIMITS = np.array([
    [-6.283185,  6.283185],   # J1
    [-2.059000,  2.094400],   # J2
    [-6.283185,  6.283185],   # J3
    [-0.191980,  3.927000],   # J4
    [-6.283185,  6.283185],   # J5
    [-1.692970,  3.141590],   # J6
    [-6.283185,  6.283185],   # J7
], dtype=np.float64)

FNAME_RE = re.compile(r"(\d+)_(\d+)_([fi])_smooth\.csv$")

def denormalize(joints, norm):
    """joints: (..., 7) tensor or array, normalized -> raw joint space."""
    j = joints.detach().cpu().numpy() if hasattr(joints, "detach") else joints
    m = norm["method"]
    if m == "minmax_neg1_pos1":
        lo, hi = norm["data_min"], norm["data_max"]
        return (j + 1.0) / 2.0 * (hi - lo) + lo
    if m == "minmax_0_1":
        lo, hi = norm["data_min"], norm["data_max"]
        return j * (hi - lo) + lo
    if m == "zscore":
        return j * norm["std"] + norm["mean"]
    if m == "joint_limits":
        lo, hi = norm["joint_limits"][:, 0], norm["joint_limits"][:, 1]
        return (j + 1.0) / 2.0 * (hi - lo) + lo
    raise ValueError(m)


def parse_filename(path):
    m = FNAME_RE.match(os.path.basename(path))
    if m is None:
        raise ValueError(f"Bad filename: {path}")
    return int(m.group(1)), int(m.group(2)), m.group(3)


def find_transitions(gripper):
    """Return list of (index, 'close'|'open') for every gripper change.
    Index is the first sample where the new value appears."""
    g = np.asarray(gripper).astype(int)
    d = np.diff(g)
    out = []
    for i in np.where(d != 0)[0]:
        out.append((int(i + 1), "close" if d[i] == -1 else "open"))
    return out


def trim_safety(joints, gripper, buffer=POST_RELEASE_BUFFER):
    """Cut the trailing safety motion that happens after the final release."""
    transitions = find_transitions(gripper)
    opens = [idx for idx, k in transitions if k == "open"]
    if not opens:
        raise ValueError("No gripper-open transition; cannot locate release.")
    cut = min(opens[-1] + buffer, len(gripper))
    return joints[:cut], gripper[:cut], cut


def find_anchors(gripper):
    """Find (t1, t2) for grasp (1->0) and release (0->1) in a trimmed demo."""
    transitions = find_transitions(gripper)
    closes = [idx for idx, k in transitions if k == "close"]
    opens = [idx for idx, k in transitions if k == "open"]
    if not closes or not opens:
        raise ValueError("Need at least one close and one open transition.")
    if len(closes) > 1 or len(opens) > 1:
        print(f"  WARNING: multiple grasp/release cycles "
              f"(closes={closes}, opens={opens}); using outermost.")
    return closes[0], opens[-1]


def lerp(seg, n_out):
    """Linear interpolate a (n_in, D) segment to (n_out, D)."""
    if n_out == 0:
        return np.empty((0, seg.shape[1]))
    n_in = len(seg)
    if n_in == 0:
        raise ValueError("cannot interpolate empty segment to non-empty target")
    if n_in == 1 or n_out == 1:
        return np.repeat(seg[:1], n_out, axis=0)
    x_in = np.linspace(0.0, 1.0, n_in)
    x_out = np.linspace(0.0, 1.0, n_out)
    return np.stack(
        [np.interp(x_out, x_in, seg[:, d]) for d in range(seg.shape[1])],
        axis=1,
    )


def resample(joints, t1, t2, t1_out, t2_out, target_len):
    """Resample joints to target_len with t1->t1_out, t2->t2_out."""
    a = lerp(joints[:t1],   t1_out)
    b = lerp(joints[t1:t2], t2_out - t1_out)
    c = lerp(joints[t2:],   target_len - t2_out)
    joints_out = np.vstack([a, b, c])
    gripper_out = np.empty(target_len, dtype=np.int64)
    gripper_out[:t1_out] = 1
    gripper_out[t1_out:t2_out] = 0
    gripper_out[t2_out:] = 1
    return joints_out, gripper_out


def load_csv(path):
    df = pd.read_csv(path)
    joints = df[[f"J{i}" for i in range(1, N_JOINTS + 1)]].to_numpy(np.float64)
    gripper = df["gripper"].to_numpy(np.int64)
    return joints, gripper


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
def compute_norm_stats(joints_stack):
    """joints_stack: (M, T, N_JOINTS). Returns per-joint stats dict."""
    flat = joints_stack.reshape(-1, N_JOINTS)
    return {
        "data_min": flat.min(axis=0),
        "data_max": flat.max(axis=0),
        "mean":     flat.mean(axis=0),
        "std":      flat.std(axis=0),
    }


def _safe_range(lo, hi, eps=1e-12):
    rng = hi - lo
    return np.where(np.abs(rng) < eps, 1.0, rng)


def _safe_std(std, eps=1e-12):
    return np.where(std < eps, 1.0, std)


def normalize_joints(joints, stats, method):
    """Per-joint normalization. joints: (..., N_JOINTS)."""
    if method == "minmax_neg1_pos1":
        lo, hi = stats["data_min"], stats["data_max"]
        return 2.0 * (joints - lo) / _safe_range(lo, hi) - 1.0
    if method == "minmax_0_1":
        lo, hi = stats["data_min"], stats["data_max"]
        return (joints - lo) / _safe_range(lo, hi)
    if method == "zscore":
        return (joints - stats["mean"]) / _safe_std(stats["std"])
    if method == "joint_limits":
        lo, hi = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
        return 2.0 * (joints - lo) / _safe_range(lo, hi) - 1.0
    raise ValueError(f"Unknown normalization method: {method!r}")


def _format_vec(v):
    return "[" + ", ".join(f"{x:+.3f}" for x in v) + "]"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(RAW_DIR, "*_smooth.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSVs found in {RAW_DIR}")

    # ----- pass 1: trim + locate transitions, gather stats -----
    records = []
    print(f"{'file':32s}  {'T':>6s}  {'t1':>6s} (frac)  {'t2':>6s} (frac)")
    for p in paths:
        glass_id, rack_id, direction = parse_filename(p)
        joints, gripper = load_csv(p)
        j_t, g_t, trim_idx = trim_safety(joints, gripper)
        t1, t2 = find_anchors(g_t)
        T = len(g_t)
        records.append(dict(
            glass_id=glass_id, rack_id=rack_id, direction=direction,
            joints=j_t, gripper=g_t,
            t1=t1, t2=t2, T=T,
            trim_idx=trim_idx, orig_len=len(gripper),
        ))
        print(f"{os.path.basename(p):32s}  {T:6d}  "
              f"{t1:6d} ({t1/T:.2f})  {t2:6d} ({t2/T:.2f})")

    t1_frac = float(np.mean([r["t1"] / r["T"] for r in records]))
    t2_frac = float(np.mean([r["t2"] / r["T"] for r in records]))
    t1_out = max(1, min(int(round(t1_frac * TARGET_LEN)), TARGET_LEN - 2))
    t2_out = max(t1_out + 1, min(int(round(t2_frac * TARGET_LEN)), TARGET_LEN - 1))
    print(f"\nMean t1/T = {t1_frac:.3f}  ->  t1_out = {t1_out}")
    print(f"Mean t2/T = {t2_frac:.3f}  ->  t2_out = {t2_out}\n")

    # ----- pass 2: resample to TARGET_LEN, group by direction -----
    fwd, inv = {}, {}
    for r in records:
        j_out, _ = resample(r["joints"], r["t1"], r["t2"],
                            t1_out, t2_out, TARGET_LEN)
        # save joints only; gripper is reconstructible from t1_out/t2_out in metadata
        traj = j_out
        key = (r["glass_id"], r["rack_id"])
        store = fwd if r["direction"] == "f" else inv
        if key in store:
            print(f"WARNING: duplicate key {key} for direction {r['direction']}")
        store[key] = (traj, r)

    keys = sorted(set(fwd) & set(inv))
    missing = sorted(set(fwd) ^ set(inv))
    if missing:
        print(f"WARNING: unpaired keys: {missing}")

    fwd_arr = np.stack([fwd[k][0] for k in keys])
    inv_arr = np.stack([inv[k][0] for k in keys])

    # ----- normalize joints (pooled forward + inverse) -----
    pooled = np.concatenate([fwd_arr, inv_arr], axis=0)
    norm_stats = compute_norm_stats(pooled)
    print(f"Joint stats (pre-normalization, pooled fwd+inv over {len(pooled)} demos):")
    print(f"  data_min = {_format_vec(norm_stats['data_min'])}")
    print(f"  data_max = {_format_vec(norm_stats['data_max'])}")
    print(f"  mean     = {_format_vec(norm_stats['mean'])}")
    print(f"  std      = {_format_vec(norm_stats['std'])}")

    fwd_arr = normalize_joints(fwd_arr, norm_stats, NORMALIZATION).astype(np.float64)
    inv_arr = normalize_joints(inv_arr, norm_stats, NORMALIZATION).astype(np.float64)
    print(f"\nNormalization: method={NORMALIZATION}")
    print(f"  fwd_arr range after norm: [{fwd_arr.min():+.4f}, {fwd_arr.max():+.4f}]")
    print(f"  inv_arr range after norm: [{inv_arr.min():+.4f}, {inv_arr.max():+.4f}]")

    metadata = {
        "keys": keys,                  # [(glass_id, rack_id), ...]
        "t1_out": t1_out,
        "t2_out": t2_out,
        "target_len": TARGET_LEN,
        "post_release_buffer": POST_RELEASE_BUFFER,
        "forward_t1_t2_T": [(fwd[k][1]["t1"], fwd[k][1]["t2"], fwd[k][1]["T"]) for k in keys],
        "inverse_t1_t2_T": [(inv[k][1]["t1"], inv[k][1]["t2"], inv[k][1]["T"]) for k in keys],
        "forward_orig_len": [fwd[k][1]["orig_len"] for k in keys],
        "inverse_orig_len": [inv[k][1]["orig_len"] for k in keys],
        # Per-joint normalization. All stats saved regardless of method, plus
        # the chosen method tag and the physical JOINT_LIMITS table for
        # reference.
        "normalization": {
            "method":       NORMALIZATION,
            "data_min":     norm_stats["data_min"],
            "data_max":     norm_stats["data_max"],
            "mean":         norm_stats["mean"],
            "std":          norm_stats["std"],
            "joint_limits": JOINT_LIMITS,
            "n_joints":     N_JOINTS,
        },
    }

    np.save(os.path.join(OUT_DIR, "forward_data.npy"), fwd_arr)
    np.save(os.path.join(OUT_DIR, "inverse_data.npy"), inv_arr)
    np.save(os.path.join(OUT_DIR, "metadata.npy"), metadata, allow_pickle=True) # type: ignore

    print(f"\nsaved forward_data.npy  shape={fwd_arr.shape}")
    print(f"saved inverse_data.npy  shape={inv_arr.shape}")
    print(f"saved metadata.npy      paired demos={len(keys)}")


    tool_outlines = np.load('raw_data/proc_img/tool_outlines.npz')
    image_data = np.zeros((6, 40, 40), dtype=np.float32)
    image_names = ["glass1", "glass2", "glass3", "glass4", "glass5", "glass6"]
    for i in range(6):
        image_data[i] = tool_outlines[image_names[i]]
    np.save(os.path.join(OUT_DIR, "image_data.npy"), image_data)
    print(f"saved image_data.npy  shape={image_data.shape}")

    pos_data = np.linspace(-1, 1, 9).reshape(9, 1).astype(np.float32)
    np.save(os.path.join(OUT_DIR, "pos_data.npy"), pos_data)
    print(f"saved pos_data.npy  shape={pos_data.shape}")


if __name__ == "__main__":
    main()