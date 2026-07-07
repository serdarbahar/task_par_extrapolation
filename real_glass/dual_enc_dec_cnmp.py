import torch
import torch.nn as nn
import loss_utils

def get_context(data_index, IMG, POS):
    # IMG: (6, 1600), POS: (9, 1)
    img_context = IMG[data_index // 9]  # (1600,)
    pos_context = POS[data_index % 9]  # (1,)
    return img_context, pos_context

class DualEncoderDecoder(nn.Module):
    def __init__(self, d_x, d_y1, d_y2, d_param, **kwargs):
        super(DualEncoderDecoder, self).__init__()
        
            
        self.d_x = d_x
        self.d_y1 = d_y1
        self.d_y2 = d_y2
        self.param_dim = d_param

        self.dropout_p = kwargs.get('dropout_p', [0.5, 0.1])
        self.learned_param_dim = kwargs.get('learned_param_dim', 32)
        self.activation_cls = kwargs.get('activation_cls', nn.ReLU)
        self.conv_dims = kwargs.get('conv_dims', [8, 16, 32])
        self.encoder_dims = kwargs.get('encoder_dims', [256, 256, 256, 256])
        self.decoder_hidden_dims = kwargs.get('decoder_hidden_dims', [256, 256, 256])
        self.batch_size = kwargs.get('batch_size', 16)

        # --- Constructing Layers ---
        self.param_cnn = self._build_cnn(in_channels=1, conv_dims=self.conv_dims)
        
        self.param_cnn_head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.dropout_p[0]),
            nn.Linear(self.conv_dims[-1] * 5 * 5, self.learned_param_dim), 
            nn.LayerNorm(self.learned_param_dim),          
            self.activation_cls(),
            nn.Dropout(p=self.dropout_p[1]),
            nn.Linear(self.learned_param_dim, self.learned_param_dim)
        )

        self.encoder1 = self._build_mlp(input_dim=d_x + d_y1, hidden_dims=self.encoder_dims[:-1], output_dim=self.encoder_dims[-1])
        self.encoder2 = self._build_mlp(input_dim=d_x + d_y2, hidden_dims=self.encoder_dims[:-1], output_dim=self.encoder_dims[-1])

        dec_input_dim = d_x + self.encoder_dims[-1] + self.learned_param_dim
        self.decoder1 = self._build_mlp(input_dim=dec_input_dim, hidden_dims=self.decoder_hidden_dims, output_dim=(d_y1 - 1) * 2)
        self.decoder2 = self._build_mlp(input_dim=dec_input_dim, hidden_dims=self.decoder_hidden_dims, output_dim=(d_y2 - 1) * 2)

    def _build_cnn(self, in_channels, conv_dims):
        layers = []
        current_in_channels = in_channels
        for out_channels in conv_dims:
            layers.extend([nn.Conv2d(current_in_channels, out_channels, kernel_size=3, stride=1, padding=1), 
                            nn.BatchNorm2d(out_channels), self.activation_cls(), nn.MaxPool2d(kernel_size=2, stride=2)])
            current_in_channels = out_channels
        return nn.Sequential(*layers)

    def _build_mlp(self, input_dim, hidden_dims, output_dim):
        layers = []
        current_in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(current_in_dim, h_dim), nn.LayerNorm(h_dim), self.activation_cls()])
            current_in_dim = h_dim
        layers.append(nn.Linear(current_in_dim, output_dim))
        return nn.Sequential(*layers)

    def forward(self, obs, params, mask, x_tar, extra_pass, p=0):
        # obs: (num_traj, max_obs_num, 2*d_x + d_y1 + d_y2) 
        # mask: (num_traj, max_obs_num, 1)
        # x_tar: (num_traj, num_tar, d_x)

        # All scratch tensors below are created on the input's device so the
        # module works transparently on either CPU or CUDA.
        device = obs.device

        mask_forward, mask_inverse = mask[0], mask[1] # (num_traj, max_obs_num, max_obs_num)

        obs_f = obs[:, :, :self.d_x+self.d_y1]  # (num_traj, max_obs_num, d_x + d_y1)
        obs_i = obs[:, :, self.d_x+self.d_y1: 2*self.d_x+self.d_y1+self.d_y2]  # (num_traj, max_obs_num, d_x + d_y2)
        params = params.reshape(-1, 1, 40, 40)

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

        latent = torch.zeros(0, device=device)
        if p == 0:
            p1 = torch.rand(1, device=device)
            p2 = torch.rand(1, device=device)
            p1 = p1 / (p1 + p2)
            if not extra_pass:
                latent = L_F * p1 + L_I * (1-p1)  # (num_traj, num_tar, 128)
            else:
                latent = L_F
        elif p == 1:
            latent = L_F # (1, num_tar, 128) , used for validation pass
        elif p == 2:
            latent = L_I

        params =self.param_cnn_head(self.param_cnn(params)).unsqueeze(1)  # (num_traj*num_tar, learned_param_dim)
        params = params.expand(-1, x_tar.shape[1], -1)  # (num_traj, num_tar, 4)
        param = params.expand(-1, x_tar.shape[1], -1)  # (num_traj, num_tar, d_param)
        latent_with_par = torch.cat((latent, param), dim=-1)  # (num_traj, num_tar, 128 + 1)
        concat = torch.cat((latent_with_par, x_tar), dim=-1)  # (num_traj, num_tar, 128 + d_x) 
        output1 = self.decoder1(concat)  # (num_traj, num_tar, 2*d_y1)

        if extra_pass:
            return torch.cat((output1, output1), dim=-1), L_F, L_F, extra_pass

        output2 = self.decoder2(concat)  # (num_traj, num_tar, 2*d_y2)
        # (num_traj, num_tar, 2*d_y1 + 2*d_y2)
        return torch.cat((output1, output2), dim=-1), L_F, L_I, extra_pass
    
    def get_training_sample(self, extra_pass, validation_indices, visible, valid_inverses, demo_data,
                            OBS_MAX, d_N, d_x, d_y1, d_y2, d_param, time_len):
        # Fully vectorized over the batch (num_traj): the original per-trajectory
        # Python loop (and its inner scalar-assignment loops over observation
        # points) is replaced with batched tensor ops. Every tensor is built on
        # the model's device, so the returned batch is ready to feed straight
        # into forward() with no host<->device copies.
        #
        # Demo availability is now THREE-WAY (see train.build_dataset_spec):
        #   - visible[i] == False        -> 'none'   : never sampled, in EITHER pass
        #   - valid_inverses[i] == True  -> 'pair'    : forward + inverse available
        #   - visible & ~valid_inverses  -> 'forward' : forward-only (auxiliary) demo
        # Behaviour is otherwise preserved, including:
        #   - excluding validation demos (and, in the paired pass, forward-only
        #     demos whose inverse counterpart is missing),
        #   - filling inverse observations/mask only for trajectories that have a
        #     valid inverse,
        #   - the random obs-count-per-trajectory scheme.
        # NOTE the only intentional difference vs. the original loop is the RNG
        # *draw order*, so seeded runs are not bit-identical, but the sampling
        # distribution is unchanged. The observation indices are obtained by
        # drawing a full row of OBS_MAX indices without replacement and keeping
        # the first obs_num_* of them; the prefix of a without-replacement draw
        # is distributed exactly like a shorter without-replacement draw.

        X1, X2, Y1, Y2, IMG, POS = demo_data

        device = next(self.parameters()).device
        num_traj = self.batch_size
        max_obs_num = OBS_MAX

        # --- Choose which trajectories to use -----------------------------------
        traj_multinom = torch.ones(d_N, device=device)
        traj_multinom[validation_indices] = 0.0                 # never train on validation demos

        visible_t = torch.as_tensor(visible, dtype=torch.bool, device=device)
        valid_inv = torch.as_tensor(valid_inverses, dtype=torch.bool, device=device)

        traj_multinom[~visible_t] = 0.0                         # 'none' demos: hidden in EVERY pass
        if not extra_pass:
            traj_multinom[~valid_inv] = 0.0                     # paired pass: only demos that have an inverse
        traj_indices = torch.multinomial(traj_multinom, num_traj, replacement=False)  # (num_traj,)
        traj_valid_inv = valid_inv[traj_indices].float()                              # (num_traj,)

        # --- Random number of observation points per trajectory -----------------
        obs_num_f = torch.randint(0, OBS_MAX, (num_traj,), device=device) + 1  # (num_traj,)
        obs_num_i = torch.randint(0, OBS_MAX, (num_traj,), device=device) + 1  # (num_traj,)

        # Length masks: 1 for the first obs_num_* positions, 0 afterwards. The
        # inverse mask is additionally gated by whether the trajectory has a valid
        # inverse (matching the original `if valid_inverses[traj_index]:` guard).
        ar = torch.arange(max_obs_num, device=device).unsqueeze(0)            # (1, max_obs_num)
        len_mask_f = (ar < obs_num_f.unsqueeze(1)).float()                    # (num_traj, max_obs_num)
        len_mask_i = (ar < obs_num_i.unsqueeze(1)).float() * traj_valid_inv.unsqueeze(1)

        # --- Sample observation time-step indices -------------------------------
        unif = torch.ones(num_traj, time_len, device=device)
        obs_idx_f = torch.multinomial(unif, max_obs_num, replacement=False)   # (num_traj, max_obs_num)
        obs_idx_i = torch.multinomial(unif, max_obs_num, replacement=False)   # (num_traj, max_obs_num)

        # --- Gather observation values ------------------------------------------
        x1_ref = X1[0]  # (time_len, d_x)  shared query grid for the forward task
        x2_ref = X2[0]  # (time_len, d_x)  shared query grid for the inverse task

        obs_x_f = x1_ref[obs_idx_f]                       # (num_traj, max_obs_num, d_x)
        obs_y_f = Y1[traj_indices[:, None], obs_idx_f]    # (num_traj, max_obs_num, d_y1)
        obs_x_i = x2_ref[obs_idx_i]                       # (num_traj, max_obs_num, d_x)
        obs_y_i = Y2[traj_indices[:, None], obs_idx_i]    # (num_traj, max_obs_num, d_y2)

        # Zero out padded positions (and, for the inverse, invalid-inverse demos).
        obs_x_f = obs_x_f * len_mask_f.unsqueeze(-1)
        obs_y_f = obs_y_f * len_mask_f.unsqueeze(-1)
        obs_x_i = obs_x_i * len_mask_i.unsqueeze(-1)
        obs_y_i = obs_y_i * len_mask_i.unsqueeze(-1)

        observations = torch.cat((obs_x_f, obs_y_f, obs_x_i, obs_y_i), dim=-1)
        # (num_traj, max_obs_num, 2*d_x + d_y1 + d_y2)

        # --- Diagonal masks consumed by the masked-mean in forward() ------------
        eye = torch.eye(max_obs_num, device=device).unsqueeze(0)  # (1, max_obs_num, max_obs_num)
        mask_forward = eye * len_mask_f.unsqueeze(-1)             # (num_traj, max_obs_num, max_obs_num)
        mask_inverse = eye * len_mask_i.unsqueeze(-1)

        # --- Task parameter (image) per trajectory ------------------------------
        params = IMG[traj_indices // 9].unsqueeze(1)             # (num_traj, 1, d_param)

        # --- One random query/target time-step per trajectory -------------------
        target_index = torch.multinomial(unif, 1).squeeze(1)     # (num_traj,)
        target_X = x1_ref[target_index].unsqueeze(1)             # (num_traj, 1, d_x)
        target_Y1 = Y1[traj_indices, target_index].unsqueeze(1)  # (num_traj, 1, d_y1)
        target_Y2 = Y2[traj_indices, target_index].unsqueeze(1)  # (num_traj, 1, d_y2)

        return observations, params, [mask_forward, mask_inverse], target_X, target_Y1, target_Y2, extra_pass
    
def loss(output, target_f, target_i, d_y1, d_y2, d_param, L_F, L_I, extra_pass):
    
    log_prob = loss_utils.log_prob_loss(output, target_f, target_i, d_y1, d_y2, d_param, extra_pass) # scalar
 
    lambda1 = 1.0

    return lambda1 * log_prob