from torch.optim.lr_scheduler import LambdaLR
import torch
import torch.optim as optim
import numpy as np
import validate_model
import dual_enc_dec_cnmp as dual_enc_dec_cnmp
from tqdm import tqdm
import wandb # 1. Import wandb

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def get_training(seed, obs_max, p_aux):
    # --- Move hyperparams to the top for WandB config ---
    EPOCHS = 12_500
    learning_rate = 1e-3
    batch_size = 16

    # 2. Initialize WandB run for this specific hyperparameter combination
    wandb.init(
        project="task-param-exp-synth", # Replace with your project name
        name=f"seed_{seed}_obs_{obs_max}_paux_{p_aux}",
        config={
            "seed": seed,
            "obs_max": obs_max,
            "p_aux": p_aux,
            "epochs": EPOCHS,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "architecture": "DualEncoderDecoder"
        }
    )

    Y1_Paired = torch.tensor(np.load(f"data/complete/Y1_Complete_{seed}.npy"), dtype=torch.float32, device=device)
    Y2_Paired = torch.tensor(np.load(f"data/complete/Y2_Complete_{seed}.npy"), dtype=torch.float32, device=device)
    C_Paired = torch.tensor(np.load(f"data/complete/C_Complete_{seed}.npy"), dtype=torch.float32, device=device)
    Y1_Extra = torch.tensor(np.load("data/extra/Y1_Extra.npy"), dtype=torch.float32, device=device)
    Y2_Extra = torch.tensor(np.load("data/extra/Y2_Extra.npy"), dtype=torch.float32, device=device)
    C_Extra = torch.tensor(np.load("data/extra/C_Extra.npy"), dtype=torch.float32, device=device)

    Y1 = torch.cat((Y1_Paired, Y1_Extra), dim=0)
    Y2 = torch.cat((Y2_Paired, Y2_Extra), dim=0)
    C = torch.cat((C_Paired, C_Extra), dim=0)

    num_demo = Y1.shape[0]
    time_len = Y1.shape[1]

    X1 = torch.linspace(0, 1, time_len, device=device).repeat(num_demo, 1).reshape(num_demo, -1, 1)
    X2 = torch.linspace(0, 1, time_len, device=device).repeat(num_demo, 1).reshape(num_demo, -1, 1)

    valid_inverses = torch.tensor(
            [True for _ in range(10)] + [False for _ in range(10)], 
            dtype=torch.bool, 
            device=device
        )

    d_x = 1
    d_y1 = Y1.shape[2]
    d_y2 = Y2.shape[2]
    d_param = C.shape[1]
    d_N = num_demo
    validation_indices = [7] #+ [i for i in range(14)]
    demo_data = [X1, X2, Y1, Y2, C]

    errors = []
    losses = []

    def train(model, optimizer, scheduler, EPOCHS, save_path):
        error = 0
        
        for i in tqdm(range(EPOCHS), desc="Epoch", position=3, leave=False):
            obs, params, mask, x_tar, y_tar_f, y_tar_i, extra_pass = model.get_training_sample()
            optimizer.zero_grad()
            output, L_F, L_I, extra_pass = model(obs, params, mask, x_tar, extra_pass)
            
            loss = dual_enc_dec_cnmp.loss(output, y_tar_f, y_tar_i, d_y1, d_y2, L_F.squeeze(1), L_I.squeeze(1), extra_pass)
            loss.backward()
            optimizer.step()
            scheduler.step()

            # 3. Log training loss at every step (or you can indent it to log every 100 steps)
            wandb.log({"train_loss": loss.item(), "epoch": i})

            if i % 100 == 0 and i > 0:
                losses.append(loss.item())
                error = validate_model.val(model, validation_indices, i, demo_data, d_x, d_y1, d_y2)
                errors.append(error)
                
                # 4. Log validation metrics
                wandb.log({"val_error": error, "epoch": i})

                if errors[-1] == min(errors):
                    torch.save(model.state_dict(), save_path + '.pth')
                    # Optional: Log the best model artifact to wandb
                    # wandb.save(save_path + '.pth')

    model = dual_enc_dec_cnmp.DualEncoderDecoder(demo_data, d_x, d_y1, d_y2, d_param, d_N, 
                                                 obs_max, time_len, batch_size, 
                                                 valid_inverses, True, p_aux, device)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: 1 if epoch < 10_000 else 1e-1 if epoch < 250_000 else 1e-2)
    save_path = 'save/extra_model_' + str(seed) + '_' + str(obs_max) + '_' + str(p_aux)

    train(model, optimizer, scheduler, EPOCHS, save_path)

    # 5. Finish the run so the next loop iteration starts a fresh run
    wandb.finish()


if __name__ == "__main__":
    # Ensure you are logged in before running
    # You can run `wandb login` in your terminal beforehand
    
    seeds = [0, 2, 4, 6, 8]
    obs_max_grid = [1, 15, 50, 100]
    p_aux_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for seed in tqdm(seeds, desc="Seed", position=0):
        for obs_max in tqdm(obs_max_grid, desc="Obs Max", position=1, leave=False):
            for p_aux in tqdm(p_aux_grid, desc="P Aux", position=2, leave=False):
                get_training(seed, obs_max, p_aux)