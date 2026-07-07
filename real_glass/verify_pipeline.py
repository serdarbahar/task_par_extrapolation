"""
Sanity check on the preprocess + postprocess pipeline.

Round-trips a single raw CSV (downsample to 200 -> upsample back) and
reports per-joint RMSE in degrees, plus where in the trajectory the error
concentrates. If --save-csv is set, writes the reconstructed trajectory
as a CSV so you can run it on the robot to confirm execution still works.

Usage:
    python verify_pipeline.py raw_data/raw_demo/3_4_f_smooth.csv
    python verify_pipeline.py raw_data/raw_demo/3_4_f_smooth.csv --save-csv
    python verify_pipeline.py raw_data/raw_demo/3_4_f_smooth.csv --plot
"""

import os
import argparse
import numpy as np

from preprocess import (
    load_csv, trim_safety, find_anchors, resample,
    TARGET_LEN, N_JOINTS,
)
from postprocess import upsample, write_csv


def phase_rmse_deg(err, t1, t2, T):
    """Split RMSE-in-degrees into phase A, B, C plus boundary points."""
    err_deg = np.degrees(err)  # (T, 7)
    def rms(slc):
        if slc.size == 0:
            return float("nan")
        return float(np.sqrt(np.mean(slc ** 2)))
    return {
        "phase A (approach)":  rms(err_deg[:t1]),
        "phase B (transport)": rms(err_deg[t1:t2]),
        "phase C (release)":   rms(err_deg[t2:]),
        "at grasp (t1±2)":     rms(err_deg[max(0, t1-2):min(T, t1+3)]),
        "at release (t2±2)":   rms(err_deg[max(0, t2-2):min(T, t2+3)]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="path to raw CSV")
    parser.add_argument("--meta", default="pre_data/metadata.npy",
                        help="metadata.npy (for canonical t1_out/t2_out anchors)")
    parser.add_argument("--save-csv", action="store_true",
                        help="save reconstructed trajectory to <out-dir>/<name>_recon.csv")
    parser.add_argument("--out-dir", default="post_data")
    parser.add_argument("--target-len", type=int, default=None,
                        help="length to upsample back to (default: original trimmed length)")
    parser.add_argument("--plot", action="store_true",
                        help="save overlay plot to verify_<name>.png")
    args = parser.parse_args()

    meta = np.load(args.meta, allow_pickle=True).item()
    t1_canon, t2_canon = meta["t1_out"], meta["t2_out"]

    joints, gripper = load_csv(args.csv)
    j_t, g_t, _ = trim_safety(joints, gripper)
    t1, t2 = find_anchors(g_t)
    T_trim = len(g_t)
    target = args.target_len if args.target_len else T_trim

    # downsample (uses canonical anchors, like training data does)
    j_200, _ = resample(j_t, t1, t2, t1_canon, t2_canon, TARGET_LEN)
    # pred is joints-only — gripper will be reconstructed by upsample
    pred = j_200

    # upsample back: place output anchors at the demo's natural positions, so
    # round-trip measures interpolation fidelity (not canonical anchor warping)
    if target == T_trim:
        recon, t1_new, t2_new = upsample(
            pred, t1_canon, t2_canon, target, t1_out=t1, t2_out=t2,
        )
    else:
        recon, t1_new, t2_new = upsample(pred, t1_canon, t2_canon, target)

    print(f"\nfile: {args.csv}")
    print(f"trimmed length: {T_trim}  (orig {len(gripper)})  t1={t1}  t2={t2}")
    print(f"upsample to len={target}  t1_new={t1_new}  t2_new={t2_new}")

    if target == T_trim:
        err = recon[:, :N_JOINTS] - j_t            # (T, 7)
        per_joint_deg = np.degrees(np.sqrt(np.mean(err ** 2, axis=0)))
        overall_deg = float(np.degrees(np.sqrt(np.mean(err ** 2))))

        print(f"\nper-joint RMSE (deg):")
        for i, e in enumerate(per_joint_deg, 1):
            print(f"  joint{i}: {e:.3f}")
        print(f"overall: {overall_deg:.3f} deg")

        print(f"\nRMSE by phase (deg):")
        for k, v in phase_rmse_deg(err, t1, t2, T_trim).items():
            print(f"  {k:22s} {v:.3f}")
        print("\n(This round-trip uses the demo's own t1/t2 as upsample targets, "
              "so it measures only the 200-step compression loss — not the "
              "canonical-anchor warping used at training time. Expect well under "
              "1 deg overall on smooth demos.)")
    else:
        print("(RMSE skipped because target_len != trimmed length)")

    if args.save_csv:
        os.makedirs(args.out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(args.csv))[0].replace("_smooth", "")
        out_path = os.path.join(args.out_dir, f"{name}_recon.csv")
        write_csv(recon, out_path)
        print(f"saved recon: {out_path}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return
        if target != T_trim:
            print("(--plot only meaningful when target_len == trimmed length)")
            return
        name = os.path.splitext(os.path.basename(args.csv))[0]
        fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
        axes = axes.flatten()
        t = np.arange(T_trim)
        for i in range(7):
            axes[i].plot(t, j_t[:, i], label="original-trimmed", lw=1.5)
            axes[i].plot(t, recon[:, i], label="reconstructed", lw=1.0, ls="--")
            axes[i].axvline(t1, color="g", lw=0.5, ls=":")
            axes[i].axvline(t2, color="r", lw=0.5, ls=":")
            axes[i].set_title(f"joint{i+1}")
            if i == 0:
                axes[i].legend(loc="best", fontsize=8)
        axes[7].plot(t, g_t, label="orig gripper", lw=1.5)
        axes[7].plot(t, recon[:, 7].astype(int), label="recon gripper", lw=1.0, ls="--")
        axes[7].set_title("gripper")
        axes[7].legend(loc="best", fontsize=8)
        plt.tight_layout()
        out_png = f"verify_{name}.png"
        plt.savefig(out_png, dpi=120)
        print(f"saved plot: {out_png}")


if __name__ == "__main__":
    main()