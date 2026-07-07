import torch
import torch.nn as nn
import loss_utils


class DualEncoderDecoder(nn.Module):
    def __init__(self, demo_data, d_x, d_y1, d_y2, d_param, d_N, 
                 obs_max, time_len, batch_size,
                 valid_inverses, unpaired_traj, p_aux, device):
        super(DualEncoderDecoder, self).__init__()
        self.device = device

        self.d_x = d_x
        self.d_y1 = d_y1
        self.d_y2 = d_y2
        self.d_param = d_param
        self.d_N = d_N 
        self.param_dim = d_param
        self.time_len = time_len
        self.T = torch.ones(time_len, device=device)
        self.learned_param_dim = 64
        self.batch_size = batch_size
        self.obs_max = obs_max
        self.demo_data = demo_data
        self.valid_inverses = valid_inverses.to(device)
        self.unpaired_traj = unpaired_traj
        self.p_aux = p_aux

        self.mlp = nn.Sequential(
            nn.Linear(d_param, 64), nn.LayerNorm(64), nn.ReLU(), 
            nn.Linear(64, self.learned_param_dim)
        )

        # --- Encoders with BatchNorm and Dropout ---
        # Linear -> BatchNorm -> Activation -> Dropout
        self.encoder1 = nn.Sequential(
            nn.Linear(d_x + d_y1, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 256)
        )

        self.encoder2 = nn.Sequential(
            nn.Linear(d_x + d_y2, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 256)
        )

        # --- Decoders with BatchNorm and Dropout ---
        self.decoder1 = nn.Sequential(
            nn.Linear(d_x + 256 + self.learned_param_dim, 256), nn.LayerNorm(256), nn.ReLU(), 
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, (d_y1)*2)
        )

        self.decoder2 = nn.Sequential(
            nn.Linear(d_x + 256 + self.learned_param_dim, 256), nn.LayerNorm(256), nn.ReLU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.ReLU(),
            nn.Linear(64, (d_y2)*2)
        )

    def forward(self, obs, params, mask, x_tar, extra_pass, p=0):
        # obs: (num_traj, max_obs_num, 2*d_x + d_y1 + d_y2)
        # params: (num_traj, d_param)
        # mask: (num_traj, max_obs_num, 1)
        # x_tar: (num_traj, num_tar, d_x)
        
        # Move all inputs to the correct device
        obs = obs.to(self.device)
        params = params.to(self.device)
        mask = [m.to(self.device) for m in mask]
        x_tar = x_tar.to(self.device)

        mask_forward, mask_inverse = mask[0], mask[1] # (num_traj, max_obs_num, max_obs_num)

        obs_f = obs[:, :, :self.d_x+self.d_y1]  # (num_traj, max_obs_num, d_x + d_y1)
        obs_i = obs[:, :, self.d_x+self.d_y1:2*self.d_x+self.d_y1+self.d_y2]  # (num_traj, max_obs_num, d_x + d_y2)

        r1 = self.encoder1(obs_f)  # (num_traj, max_obs_num, 128)
        masked_r1 = torch.bmm(mask_forward, r1) # (num_traj, max_obs_num, 128)
        sum_masked_r1 = torch.sum(masked_r1, dim=1) # (num_traj, 128)
        L_F = sum_masked_r1 / (torch.sum(mask_forward, dim=[1,2]).reshape(-1,1) + 1e-10)
        L_F = L_F.unsqueeze(1).expand(-1, x_tar.shape[1], -1) # (num_traj, num_tar, 128)

        if not extra_pass:
            r2 = self.encoder2(obs_i)  # (num_traj, max_obs_num, 128)
            masked_r2 = torch.bmm(mask_inverse, r2)
            sum_masked_r2 = torch.sum(masked_r2, dim=1) # (num_traj, 128)
            L_I = sum_masked_r2 / (torch.sum(mask_inverse, dim=[1,2]).reshape(-1,1) + 1e-10)
            L_I = L_I.unsqueeze(1).expand(-1, x_tar.shape[1], -1) # (num_traj, num_tar, 128)

        latent = torch.zeros(0, device=self.device)
        if p == 0:
            p1 = torch.rand(1, device=self.device)
            p2 = torch.rand(1, device=self.device)
            p1 = p1 / (p1 + p2)
            if not extra_pass:
                latent = L_F * p1 + L_I * (1-p1)  # (num_traj, num_tar, 128)
            else:
                latent = L_F
        elif p == 1:
            latent = L_F # (1, num_tar, 128) , used for validation pass
        elif p == 2:
            latent = L_I


        #concat = torch.cat((latent, x_tar), dim=-1)  # (num_traj, num_tar, 128 + d_x)
        #output1 = self.decoder1(concat)  # (num_traj, num_tar, 2*d_y1)

        param = self.mlp(params)  # (batch_size, num_tar, 4)
        param = param.expand(-1, x_tar.shape[1], -1)  # (batch_size, num_tar, 4)
        latent_with_par = torch.cat((latent, param), dim=-1)  # (batch_size, num_tar, 128 + 1)
        concat = torch.cat((latent_with_par, x_tar), dim=-1)  # (batch_size, num_tar, 128 + d_x) 
        output1 = self.decoder1(concat)  # (batch_size, num_tar, 2*d_y1)

        if extra_pass:
            return torch.cat((output1, output1), dim=-1), L_F, L_F, extra_pass

        output2 = self.decoder2(concat)  # (num_traj, num_tar, 2*d_y2)
        # (num_traj, num_tar, 2*d_y1 + 2*d_y2)
        return torch.cat((output1, output2), dim=-1), L_F, L_I, extra_pass
    
    def get_training_sample(self):
        X1, X2, Y1, Y2, C = self.demo_data

        traj_multinom = torch.ones(self.d_N, device=self.device)
        extra_pass = self.unpaired_traj and (torch.rand(1).item() < self.p_aux)
        if not extra_pass:
            traj_multinom[~self.valid_inverses] = 0

        traj_indices = torch.multinomial(traj_multinom, self.batch_size, replacement=True)
        obs_num_list = torch.randint(0, self.obs_max, (2 * self.batch_size,), device=self.device) + 1
        obs_num_f = obs_num_list[:self.batch_size]
        obs_num_i = obs_num_list[self.batch_size:]

        params = C[traj_indices].unsqueeze(1)  # (batch_size, 1, d_param)

        seq_range = torch.arange(self.obs_max, device=self.device).unsqueeze(0)
        
        valid_f = seq_range < obs_num_f.unsqueeze(1)
        mask_forward = torch.diag_embed(valid_f.float())  # Replaces torch.eye per batch
        
        valid_inv_batch = self.valid_inverses[traj_indices]
        valid_i = (seq_range < obs_num_i.unsqueeze(1)) & valid_inv_batch.unsqueeze(1)
        mask_inverse = torch.diag_embed(valid_i.float())

        idx_f = torch.rand((self.batch_size, self.time_len), device=self.device).argsort(dim=1)[:, :self.obs_max]
        idx_i = torch.rand((self.batch_size, self.time_len), device=self.device).argsort(dim=1)[:, :self.obs_max]

        obs_X1_f = X1[0][idx_f]  # (batch_size, obs_max, d_x)
        obs_Y1_f = Y1[traj_indices.unsqueeze(1), idx_f]  # (batch_size, obs_max, d_y1)
        obs_f_padded = torch.cat([obs_X1_f, obs_Y1_f], dim=-1) * valid_f.unsqueeze(-1).float()

        obs_X2_i = X2[0][idx_i]
        obs_Y2_i = Y2[traj_indices.unsqueeze(1), idx_i]
        obs_i_padded = torch.cat([obs_X2_i, obs_Y2_i], dim=-1) * valid_i.unsqueeze(-1).float()
        observations = torch.zeros((self.batch_size, self.obs_max, 2*self.d_x + self.d_y1 + self.d_y2), device=self.device)
        observations[:, :, :self.d_x + self.d_y1] = obs_f_padded
        observations[:, :, self.d_x + self.d_y1: 2*self.d_x + self.d_y1 + self.d_y2] = obs_i_padded
        
        target_index = torch.randint(0, self.time_len, (self.batch_size,), device=self.device)
        target_X = X1[0][target_index].unsqueeze(1)
        target_Y1 = Y1[traj_indices, target_index].unsqueeze(1)
        target_Y2 = Y2[traj_indices, target_index].unsqueeze(1)

        return observations, params, [mask_forward, mask_inverse], target_X, target_Y1, target_Y2, extra_pass

def loss(output, target_f, target_i, d_y1, d_y2, L_F, L_I, extra_pass):

    L_F, L_I = loss_utils.rescale_latent_representations(L_F, L_I)
    mse_of_pairs = loss_utils.compute_mse_of_pairs(L_F, L_I, extra_pass)
    distance_trajwise = loss_utils.compute_distance_trajwise(L_F, L_I, extra_pass)
    log_prob = loss_utils.log_prob_loss(output, target_f, target_i, d_y1, d_y2, extra_pass)
 
    lambda1, lambda2, lambda3 = 1.0, 0.5, 0.5

    return lambda1 * log_prob + lambda2 * mse_of_pairs + lambda3 * torch.clamp(1-distance_trajwise, min=0)


