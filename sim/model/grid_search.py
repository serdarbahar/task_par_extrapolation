"""Cartesian grid search over training hyperparameters.

Usage (from project root, where the package directory lives):
    python -m <your_package>.grid_search --config <your_package>/configs/grid.yaml

The script reads a YAML with a `baseline` section (defaults for all knobs), a
`grid` section (lists of values per searched axis), and a `run` section
(id_start, skip_if_done, manifest_path). It enumerates the full Cartesian
product of the grid, assigns sequential run_ids, snapshots each resolved config
to `save/{folder}run{id}/config.yaml`, and trains each one in-process by
calling `train_perfect_paired.run_training`. Results are appended to a CSV
manifest as they complete (so a crash never loses earlier rows). At the end,
the top-K configs by validation error are printed.
"""
import argparse
import csv
import itertools
import os
import sys
import time
import traceback

import yaml

from . import train_perfect_paired


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def expand_grid(baseline, grid):
    """Yield (axis_values, full_config) for each Cartesian combination.

    `axis_values` contains only the searched axes (useful for naming/logging).
    `full_config` is `baseline` with the axis values applied as overrides.
    If `grid` is empty, yield a single config equal to baseline.
    """
    if not grid:
        yield {}, dict(baseline)
        return
    keys = list(grid.keys())
    value_lists = [grid[k] for k in keys]
    for combo in itertools.product(*value_lists):
        axis_values = {k: v for k, v in zip(keys, combo)}
        cfg = dict(baseline)
        cfg.update(axis_values)
        yield axis_values, cfg


_ABBR = {
    "obs_max": "om",
    "paux": "pa",
    "learned_param_dim": "lpd",
    "param_mlp_depth": "pmd",
    "param_mlp_width": "pmw",
    "encoder_depth": "ed",
    "encoder_width": "ew",
    "decoder_depth": "dd",
    "decoder_width": "dw",
    "epochs": "ep",
    "learning_rate": "lr",
    "weight_decay": "wd",
}


def make_run_name(axis_values):
    """Short greppable identifier built from the searched axis values."""
    if not axis_values:
        return "baseline"
    parts = []
    for k, v in sorted(axis_values.items()):
        short = _ABBR.get(k, k)
        if isinstance(v, float):
            s = f"{v:g}".replace(".", "p")
        else:
            s = str(v)
        parts.append(f"{short}{s}")
    return "_".join(parts)


def snapshot_config(cfg, axis_values, name, path):
    """Write a resolved-config YAML for reproducibility of this single run."""
    payload = {
        "name": name,
        "grid_axes": list(axis_values.keys()),
        "axis_values": axis_values,
        "config": cfg,
    }
    with open(path, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def append_manifest(manifest_path, row, fieldnames):
    """Append a single row to the manifest CSV, writing header if new."""
    parent = os.path.dirname(manifest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    is_new = not os.path.exists(manifest_path)
    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Cartesian grid search over training hyperparameters.")
    parser.add_argument("--config", required=True, help="Path to grid YAML file.")
    parser.add_argument("--dry-run", action="store_true",
                        help="List all configs that would be run, but don't train anything.")
    parser.add_argument("--top-k", type=int, default=10,
                        help="After all runs, print top-K configs by best_val_error.")
    args = parser.parse_args()

    spec = load_yaml(args.config)
    baseline = spec.get("baseline", {}) or {}
    grid = spec.get("grid", {}) or {}
    run_spec = spec.get("run", {}) or {}

    id_start = int(run_spec.get("id_start", 100))
    skip_if_done = bool(run_spec.get("skip_if_done", True))
    manifest_path = run_spec.get("manifest_path", "logs/grid_search_manifest.csv")

    # Enumerate the grid up-front so we know the total count and can assign stable ids.
    all_runs = []
    for offset, (axis_values, cfg) in enumerate(expand_grid(baseline, grid)):
        run_id = id_start + offset
        cfg["run_id"] = run_id
        name = make_run_name(axis_values)
        all_runs.append((name, axis_values, cfg))

    print(f"Total configs in grid: {len(all_runs)}")
    print(f"  id range: {id_start} .. {id_start + len(all_runs) - 1}")
    print(f"  manifest: {manifest_path}")
    print(f"  skip_if_done: {skip_if_done}")

    if args.dry_run:
        for name, axis_values, cfg in all_runs:
            print(f"  run_id={cfg['run_id']:>4}  name={name}  axes={axis_values}")
        return

    # Manifest columns: bookkeeping first, then every config key, then a free-form error field.
    config_keys = sorted({k for _, _, c in all_runs for k in c.keys()})
    fieldnames = (
        ["run_id", "name", "status", "wall_time_s",
         "best_val_error", "best_epoch", "final_train_loss", "num_validations"]
        + [k for k in config_keys if k != "run_id"]
        + ["error"]
    )

    for name, axis_values, cfg in all_runs:
        run_id = cfg["run_id"]
        folder = cfg["folder"]
        save_path = f"save/{folder}run{run_id}/perfect_paired.pth"
        run_dir = f"save/{folder}run{run_id}"
        os.makedirs(run_dir, exist_ok=True)

        if skip_if_done and os.path.exists(save_path):
            print(f"[skip] run_id={run_id} ({name}) — checkpoint already present")
            continue

        # Snapshot the resolved config BEFORE training, so a crash still leaves a trace.
        snapshot_config(cfg, axis_values, name, os.path.join(run_dir, "config.yaml"))

        print(f"[run ] run_id={run_id} ({name})")
        t0 = time.time()
        row = {"run_id": run_id, "name": name}
        row.update({k: v for k, v in cfg.items() if k != "run_id"})

        try:
            result = train_perfect_paired.run_training(cfg)
            row.update(result)
            row["status"] = result.get("status", "completed")
            row["error"] = ""
        except Exception as e:
            tb = traceback.format_exc()
            row["status"] = "failed"
            row["best_val_error"] = None
            row["best_epoch"] = None
            row["final_train_loss"] = None
            row["num_validations"] = 0
            row["error"] = repr(e)
            print(f"[fail] run_id={run_id} ({name}): {e}", file=sys.stderr)
            print(tb, file=sys.stderr)
        finally:
            row["wall_time_s"] = round(time.time() - t0, 2)
            append_manifest(manifest_path, row, fieldnames)
            print(f"[done] run_id={run_id} ({name})  "
                  f"best_val={row.get('best_val_error')}  t={row['wall_time_s']}s")

    # Final summary: top-K rows in the manifest by best_val_error.
    print()
    print(f"=== Top {args.top_k} by best_val_error ===")
    rows = []
    try:
        with open(manifest_path, newline="") as f:
            for r in csv.DictReader(f):
                bve = r.get("best_val_error")
                if bve in (None, "", "None"):
                    continue
                try:
                    r["_bve"] = float(bve)
                except ValueError:
                    continue
                rows.append(r)
    except FileNotFoundError:
        print("(no manifest written)")
        return

    rows.sort(key=lambda r: r["_bve"])
    for r in rows[: args.top_k]:
        print(f"  run_id={r['run_id']:>4}  best_val={r['_bve']:.6f}  "
              f"best_epoch={r.get('best_epoch')}  name={r.get('name')}")


if __name__ == "__main__":
    main()
