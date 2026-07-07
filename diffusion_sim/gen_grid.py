import json, copy
from pathlib import Path

BASE = "config/1/dpmode_65M_64_16.json"
OUT  = Path("config/grid")
OUT.mkdir(parents=True, exist_ok=True)

horizons      = [32, 64, 128]
n_actions     = [4, 8, 16]
down_dims_set = [
    [256, 512, 1024],
    [128, 256, 512],
    [64,  128, 256],
]

with open(BASE) as f:
    base = json.load(f)

for h in horizons:
    for n in n_actions:
        for dd in down_dims_set:
            if n > h:           # sanity: action chunk can't exceed horizon
                continue

            cfg = copy.deepcopy(base)
            cfg["policy"]["horizon"]        = h
            cfg["policy"]["n_action_steps"] = n
            cfg["policy"]["down_dims"]      = dd

            tag       = f"h{h}_n{n}_d{dd[-1]}"          # e.g. h64_n16_d1024
            job_name  = f"dpgrid_{tag}"
            cfg["job_name"]   = job_name
            cfg["output_dir"] = f"runs/{job_name}"

            # keep wandb tidy
            if "wandb" in cfg:
                cfg["wandb"]["notes"] = tag

            with open(OUT / f"{job_name}.json", "w") as f:
                json.dump(cfg, f, indent=4)

print("done — configs in", OUT)