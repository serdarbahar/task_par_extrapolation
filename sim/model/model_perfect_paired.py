import torch
import torch.nn as nn
from . import loss_utils

class DualEncoderDecoder(nn.Module):
    def __init__(self, d_x, d_y1, d_y2, d_param,
                 encoder_hidden_dims=[64, 64, 128, 256],
                 decoder_hidden_dims=[512, 256, 256, 128, 128],
                 learned_param_dim=64,
                 task_mlp_num_layers=2,
                 activation: nn.Module = nn.GELU()):
        super(DualEncoderDecoder, self).__init__()

        self.d_x = d_x
        self.d_y1 = d_y1
        self.d_y2 = d_y2
        self.param_dim = d_param

        self.activation = activation

        self.encoder_hidden_dims = encoder_hidden_dims 
        self.decoder_hidden_dims = decoder_hidden_dims
        self.learned_param_dim = learned_param_dim
        self.task_mlp_num_layers = task_mlp_num_layers

        self.mlp = nn.Sequential()
        for i in range(self.task_mlp_num_layers-1):
            in_dim = d_param-1 if i == 0 else self.learned_param_dim
            self.mlp.add_module(f'linear_{i}', nn.Linear(in_dim, self.learned_param_dim))
            self.mlp.add_module(f'layernorm_{i}', nn.LayerNorm(self.learned_param_dim))
            self.mlp.add_module(f'relu_{i}', self.activation)
        self.mlp.add_module(f'linear_{self.task_mlp_num_layers-1}', nn.Linear(self.learned_param_dim, self.learned_param_dim))

        self.encoder1 = nn.Sequential()
        self.encoder2 = nn.Sequential()
        for i in range(len(self.encoder_hidden_dims)):
            in_dim1 = d_x + d_y1 if i == 0 else self.encoder_hidden_dims[i-1]
            in_dim2 = d_x + d_y2 if i == 0 else self.encoder_hidden_dims[i-1]
            self.encoder1.add_module(f'linear_{i}', nn.Linear(in_dim1, self.encoder_hidden_dims[i]))
            self.encoder1.add_module(f'layernorm_{i}', nn.LayerNorm(self.encoder_hidden_dims[i]))
            self.encoder1.add_module(f'relu_{i}', self.activation)
            self.encoder2.add_module(f'linear_{i}', nn.Linear(in_dim2, self.encoder_hidden_dims[i]))
            self.encoder2.add_module(f'layernorm_{i}', nn.LayerNorm(self.encoder_hidden_dims[i]))
            self.encoder2.add_module(f'relu_{i}', self.activation)

        self.decoder1 = nn.Sequential()
        self.decoder2 = nn.Sequential()

        for i in range(len(self.decoder_hidden_dims) - 1):
            in_dim = d_x + self.encoder_hidden_dims[-1] + (self.learned_param_dim+1) if i == 0 else self.decoder_hidden_dims[i-1]
            self.decoder1.add_module(f'linear_{i}', nn.Linear(in_dim, self.decoder_hidden_dims[i]))
            self.decoder1.add_module(f'layernorm_{i}', nn.LayerNorm(self.decoder_hidden_dims[i]))
            self.decoder1.add_module(f'relu_{i}', self.activation)
            self.decoder2.add_module(f'linear_{i}', nn.Linear(in_dim, self.decoder_hidden_dims[i]))
            self.decoder2.add_module(f'layernorm_{i}', nn.LayerNorm(self.decoder_hidden_dims[i]))
            self.decoder2.add_module(f'relu_{i}', self.activation)
        self.decoder1.add_module(f'linear_{len(self.decoder_hidden_dims)-1}', nn.Linear(self.decoder_hidden_dims[-2], (d_y1)*2))
        self.decoder2.add_module(f'linear_{len(self.decoder_hidden_dims)-1}', nn.Linear(self.decoder_hidden_dims[-2], (d_y2)*2))

    def forward(self, obs, params, mask, x_tar, extra_pass, p=0):
        # obs: (batch_size, max_obs_num, 2*d_x + d_y1 + d_y2) 
        # mask: (batch_size, max_obs_num, 1)
        # x_tar: (batch_size, num_tar, d_x)

        mask_forward, mask_inverse = mask[0], mask[1] # (batch_size, max_obs_num, max_obs_num)

        obs_f = obs[:, :, :self.d_x+self.d_y1]  # (batch_size, max_obs_num, d_x + d_y1)
        obs_i = obs[:, :, self.d_x+self.d_y1:2*self.d_x+self.d_y1+self.d_y2]  # (batch_size, max_obs_num, d_x + d_y2)

        param_loc = params[:, :, [0]] # (batch_size, num_tar, 4)
        param_depth = params[:, :, 1:] # (batch_size, num_tar, 50*50)

        r1 = self.encoder1(obs_f)  # (batch_size, max_obs_num, 128)
        masked_r1 = torch.bmm(mask_forward, r1) # (batch_size, max_obs_num, 128)
        sum_masked_r1 = torch.sum(masked_r1, dim=1) # (batch_size, 128)
        L_F = sum_masked_r1 / (torch.sum(mask_forward, dim=[1,2]).reshape(-1,1) + 1e-10)
        L_F = L_F.unsqueeze(1).expand(-1, x_tar.shape[1], -1) # (batch_size, num_tar, 128)

        if not extra_pass:
            r2 = self.encoder2(obs_i)  # (batch_size, max_obs_num, 128)
            masked_r2 = torch.bmm(mask_inverse, r2)
            sum_masked_r2 = torch.sum(masked_r2, dim=1) # (batch_size, 128)
            L_I = sum_masked_r2 / (torch.sum(mask_inverse, dim=[1,2]).reshape(-1,1) + 1e-10)
            L_I = L_I.unsqueeze(1).expand(-1, x_tar.shape[1], -1) # (batch_size, num_tar, 128)

        latent = torch.zeros(0)
        if p == 0:
            p1 = torch.rand(1)
            p2 = torch.rand(1)
            p1 = p1 / (p1 + p2)
            if not extra_pass:
                latent = L_F * p1 + L_I * (1-p1)  # (batch_size, num_tar, 128)
            else:
                latent = L_F
        elif p == 1:
            latent = L_F # (1, num_tar, 128) , used for validation pass
        elif p == 2:
            latent = L_I


        param_depth = self.mlp(param_depth)  # (batch_size, num_tar, 4)
        param_depth = param_depth.expand(-1, x_tar.shape[1], -1)  # (batch_size, num_tar, 4)
        param_loc = param_loc.expand(-1, x_tar.shape[1], -1)  # (batch_size, num_tar, 1)
        param = torch.cat((param_depth, param_loc), dim=-1)
        param = param.expand(-1, x_tar.shape[1], -1)  # (batch_size, num_tar, d_param)
        latent_with_par = torch.cat((latent, param), dim=-1)  # (batch_size, num_tar, 128 + 1)
        concat = torch.cat((latent_with_par, x_tar), dim=-1)  # (batch_size, num_tar, 128 + d_x) 
        output1 = self.decoder1(concat)  # (batch_size, num_tar, 2*d_y1)

        if extra_pass:
            return torch.cat((output1, output1), dim=-1), L_F, L_F, extra_pass

        output2 = self.decoder2(concat)  # (batch_size, num_tar, 2*d_y2)
        # (batch_size, num_tar, 2*d_y1 + 2*d_y2)
        return torch.cat((output1, output2), dim=-1), L_F, L_I, extra_pass
    
def get_training_sample(extra_pass, validation_indices, valid_inverses, demo_data, 
                        OBS_MAX, d_N, d_x, d_y1, d_y2, d_param, time_len):

    X1, X2, Y1, Y2, C = demo_data

    batch_size = 24
    
    traj_multinom = torch.ones(d_N) # multinomial distribution for trajectories

    for i in range(d_N):
        if i in validation_indices:
            traj_multinom[i] = 0


    if not extra_pass:
        for i in range(len(traj_multinom)):
            if not valid_inverses[i]:
                traj_multinom[i] = 0
    
    traj_indices = torch.multinomial(traj_multinom, batch_size, replacement=False) # random indices of trajectories

    obs_num_list = torch.randint(0, OBS_MAX, (2*batch_size,)) + 1  # random number of obs. points
    max_obs_num = OBS_MAX
    observations = torch.zeros((batch_size, max_obs_num, 2*d_x + d_y1 + d_y2))
    mask_forward = torch.zeros((batch_size, max_obs_num, max_obs_num))
    mask_inverse = torch.zeros((batch_size, max_obs_num, max_obs_num))

    params = torch.zeros((batch_size, 1, d_param))
    target_X = torch.zeros((batch_size, 1, d_x))
    target_Y1 = torch.zeros((batch_size, 1, d_y1))
    target_Y2 = torch.zeros((batch_size, 1, d_y2))

    T = torch.ones(time_len)
    for i in range(batch_size):
        traj_index = int(traj_indices[i])
        obs_num_f = int(obs_num_list[i])
        obs_num_i = int(obs_num_list[batch_size + i])

        params[i] = C[traj_index]
                      
        obs_indices_f = torch.multinomial(T, obs_num_f, replacement=False)
        obs_indices_i = torch.multinomial(T, obs_num_i, replacement=False)

        for j in range(obs_num_f):
            observations[i][j][:d_x] = X1[0][obs_indices_f[j]]
            observations[i][j][d_x:d_x+d_y1] = Y1[traj_index][obs_indices_f[j]]
            mask_forward[i][j][j] = 1

        for j in range(obs_num_i):
            if valid_inverses[traj_index]:
                observations[i][j][d_x + d_y1:2*d_x + d_y1] = X2[0][obs_indices_i[j]]
                observations[i][j][2*d_x + d_y1:] = Y2[traj_index][obs_indices_i[j]]
                mask_inverse[i][j][j] = 1
        
        target_index = torch.multinomial(T, 1)
        target_X[i] = X1[0][target_index]
        target_Y1[i] = Y1[traj_index][target_index]
        target_Y2[i] = Y2[traj_index][target_index]
        
    return observations, params, [mask_forward, mask_inverse], target_X, target_Y1, target_Y2, extra_pass
    
def loss(output, target_f, target_i, d_y1, d_y2, extra_pass):

    log_prob = loss_utils.log_prob_loss(output, target_f, target_i, d_y1, d_y2, extra_pass) # scalar
 
    lambda1 = 1.0

    return lambda1 * log_prob


