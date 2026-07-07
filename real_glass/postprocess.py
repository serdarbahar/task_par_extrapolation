"""
Postprocess a directory of predicted joint trajectories into executable CSVs.

This is the second half of the pipeline. Point it at the predictions directory
produced by infer.py:

    infer.py      -> pred_data/<glass>_<rack>_i.npy  (+ pred_data/metadata.npy)
    postprocess.py -> post_data/<glass>_<rack>_i_pred.csv

Each prediction is a joints-only (target_len, 7) array in RAW joint space
(degrees) — infer.py already denormalized it and marked the metadata
`denormalized: True`, so this script SKIPS its own denormalization by default.
Every prediction is upsampled to the execution horizon and the gripper column
is reconstructed from the canonical anchors (t1_out, t2_out) carried in the
metadata, producing 8-column CSVs.

CSV columns: joint1..joint7, gripper (binary 0/1).

Naming is NOT optional and comes entirely from metadata.npy: each entry's
`name` (e.g. "3_4_i") becomes "<name>_pred.csv". No naming flags.

Usage:
    # batch over the whole predictions directory (default execution length 6500)
    python postprocess.py --pred-dir pred_data --out-dir post_data

    # different execution length
    python postprocess.py --pred-dir pred_data --target-len 6000

    # force denormalization (only if the predictions were saved normalized and
    # metadata carries a 'normalization' block)
    python postprocess.py --pred-dir pred_data --force-denormalize
"""

import os
import argparse
import numpy as np
import pandas as pd
from preprocess import denormalize

OUT_DIR_DEFAULT = "post_data"
META_NAME_DEFAULT = "metadata.npy"
DEFAULT_TARGET_LEN = 6500
N_JOINTS = 7


def lerp(seg, n_out):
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


# ---------------------------------------------------------------------------
# Denormalization (inverse of preprocess.normalize_joints) — only used if a
# prediction is NOT already raw and metadata carries a 'normalization' block.

def upsample(pred, t1_in, t2_in, target_len, t1_out=None, t2_out=None):
    """Upsample joints-only (target_in, 7) -> (target_len, 8).

    The output includes the gripper column, reconstructed from the output
    anchors (binary: 1 for [0, t1_out), 0 for [t1_out, t2_out), 1 for
    [t2_out, target_len)).

    By default, output anchors are placed proportionally to the input anchors
    (canonical timing preserved). For pipeline verification, pass explicit
    t1_out/t2_out to land them at specific positions.
    """
    target_in = len(pred)
    if pred.shape[1] != N_JOINTS:
        raise ValueError(f"pred must have {N_JOINTS} joint columns; got {pred.shape}")
    if t1_out is None:
        t1_out = max(1, min(int(round(t1_in / target_in * target_len)), target_len - 2))
    if t2_out is None:
        t2_out = max(t1_out + 1, min(int(round(t2_in / target_in * target_len)), target_len - 1))
    if not (0 < t1_out < t2_out < target_len):
        raise ValueError(f"invalid output anchors: t1_out={t1_out}, "
                         f"t2_out={t2_out}, target_len={target_len}")

    a = lerp(pred[:t1_in],       t1_out)
    b = lerp(pred[t1_in:t2_in],  t2_out - t1_out)
    c = lerp(pred[t2_in:],       target_len - t2_out)
    joints_out = np.vstack([a, b, c])

    gripper_out = np.empty(target_len, dtype=np.int64)
    gripper_out[:t1_out] = 1
    gripper_out[t1_out:t2_out] = 0
    gripper_out[t2_out:] = 1

    return (
        np.concatenate([joints_out, gripper_out[:, None].astype(np.float64)], axis=1),
        t1_out,
        t2_out,
    )


def write_csv(traj, path):
    """Write a (T, 8) trajectory to CSV with columns joint1..joint7, gripper."""
    cols = [f"joint{i}" for i in range(1, N_JOINTS + 1)] + ["gripper"]
    df = pd.DataFrame(traj, columns=cols)
    df["gripper"] = df["gripper"].astype(int)
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True,
                        help="directory of per-episode .npy predictions + metadata.npy (from infer.py)")
    parser.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    parser.add_argument("--target-len", type=int, default=DEFAULT_TARGET_LEN,
                        help="execution horizon (default 6500)")
    parser.add_argument("--meta-name", default=META_NAME_DEFAULT,
                        help="metadata filename inside --pred-dir")
    parser.add_argument("--force-denormalize", action="store_true",
                        help="denormalize even if metadata marks predictions as already raw")
    args = parser.parse_args()

    meta_path = os.path.join(args.pred_dir, args.meta_name)
    if not os.path.isfile(meta_path):
        raise SystemExit(
            f"metadata not found: {meta_path}\n"
            "  infer.py should have written it next to the predictions."
        )
    meta = np.load(meta_path, allow_pickle=True).item()

    t1_out, t2_out = int(meta["t1_out"]), int(meta["t2_out"])
    pred_len = int(meta["target_len"])
    entries = meta["predictions"]
    already_raw = bool(meta.get("denormalized", False))
    norm = meta.get("normalization")

    os.makedirs(args.out_dir, exist_ok=True)
    n = len(entries)
    print(f"anchors: t1={t1_out}, t2={t2_out} | pred_len={pred_len} | "
          f"exec_len={args.target_len} | {n} predictions | "
          f"denorm={'skip' if (already_raw and not args.force_denormalize) else 'apply'}")

    for i, e in enumerate(sorted(entries, key=lambda x: (x["glass"], x["rack"]))):
        fpath = os.path.join(args.pred_dir, e["file"])
        if not os.path.isfile(fpath):
            raise SystemExit(f"missing prediction file referenced by metadata: {fpath}")

        pred = np.load(fpath)
        if pred.ndim != 2 or pred.shape[1] != N_JOINTS:
            raise ValueError(f"{fpath}: expected joints-only (T, {N_JOINTS}); got {pred.shape}")
        if pred.shape[0] != pred_len:
            raise ValueError(f"{fpath}: length {pred.shape[0]} != metadata target_len {pred_len}")

        if already_raw and not args.force_denormalize:
            pass                                   # infer.py already denormalized
        elif norm is not None:
            pred = denormalize(pred, norm)
        else:
            print(f"  WARN: {e['file']} not marked raw and no 'normalization' in metadata; "
                  "using values as-is.")

        exec_traj, t1_new, t2_new = upsample(pred, t1_out, t2_out, args.target_len)
        out_path = os.path.join(args.out_dir, f"{e['name']}_pred.csv")
        write_csv(exec_traj, out_path)
        print(f"[{i+1}/{n}] {out_path}  shape={exec_traj.shape}  "
              f"anchors: t1={t1_new}, t2={t2_new}")


if __name__ == "__main__":
    main()