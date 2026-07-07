import wandb
import ast
from sim.model.evaluate_test import evaluate_robust_val_error
from .train_perfect_paired import run_training

# 1. Define the Sweep Configuration
sweep_config = {
    "method": "bayes",  # Bayesian optimization (can also be "random" or "grid")
    "metric": {
        "name": "val_error",
        "goal": "minimize"
    },
    "parameters": {
        "lr": {
            "distribution": "log_uniform_values",
            "min": 1e-3,
            "max": 1e-4
        },
        "wd": {
            "distribution": "log_uniform_values",
            "min": 5e-3,
            "max": 5e-2
        },
        "paux": {
            "distribution": "uniform",
            "min": 0.10,
            "max": 0.35
        },
        "obs_max": {
            "values": [5, 15, 50, 100]
        },
        "learned_param_dim": {
            "values": [32, 64, 128]
        },
        "task_mlp_num_layers": {
            "values": [1, 2, 3, 4]
        },
        # Wandb sweeps don't handle lists well natively, so we pass them as strings
        # and evaluate them in the wrapper function.
        "encoder_hidden_dims": {
            "values": ["[128, 128, 128]", "[256, 256, 256, 256]", "[512, 512]"]
        },
        "decoder_hidden_dims": {
            "values": ["[128, 128, 128]", "[256, 256, 256, 256]", "[512, 512]"]
        }
    }
}

def sweep_wrapper():
    # 2. Initialize a wandb run
    run = wandb.init(project="task_exp_ours_pp")
    config = wandb.config

    # Parse the string representations of our lists back into actual Python lists
    enc_dims = ast.literal_eval(config.encoder_hidden_dims)
    dec_dims = ast.literal_eval(config.decoder_hidden_dims)

    # 3. Map wandb config to your run_training kwargs
    kwargs = {
        "obs_max": config.obs_max,
        "paux": config.paux,
        "encoder_hidden_dims": enc_dims,
        "decoder_hidden_dims": dec_dims,
        "learned_param_dim": config.learned_param_dim,
        "task_mlp_num_layers": config.task_mlp_num_layers,
        "lr": config.lr,
        "min_lr": 1e-6, # Kept static for this example
        "wd": config.wd,
        "data_folder": "1/",
        "run_id": run.id, # Use wandb's unique run ID for your folder naming
    }

    print(f"Starting run {run.id} with config: {kwargs}")

    # Run training (ensure run_training returns the model object)
    trained_model = run_training(**kwargs)

    # Calculate the robust test error on the fully trained model
    print("Calculating robust test error...")
    val_error = evaluate_robust_val_error(trained_model, data_folder="1/")

    # Log to wandb so the Bayesian search uses this metric
    wandb.log({
        "val_error": val_error,
    })

if __name__ == "__main__":
    # 6. Initialize the sweep on the wandb server
    # Make sure you have run `wandb login` in your terminal first.
    sweep_id = wandb.sweep(sweep_config, project="task_exp_ours_pp")

    # 7. Start the agent to execute runs
    # count=20 means it will try 20 different hyperparameter combinations before stopping.
    wandb.agent(sweep_id, function=sweep_wrapper, count=20)