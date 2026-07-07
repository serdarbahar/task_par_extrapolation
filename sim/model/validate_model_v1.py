import numpy as np
import torch
from . import utils
from . import model_predict

# =============================================================================
# Existing validation functions (unchanged)
# =============================================================================

def val(model, validation_indices, epoch_count, demo_data, d_x, d_y1, d_y2, d_param, time_len=200):

    model.eval()
    [_, __, Y1, Y2, C] = demo_data
    error = 0
    plot_id = np.random.randint(0, len(validation_indices))
    for validation_idx in validation_indices:
        time = np.linspace(0, 1, time_len)
        idx = np.random.permutation(time_len)
        idx = [0]

        time = [time[i] for i in idx]
        f_condition_points = [[t, Y1[validation_idx, i:i+1]] for t,i in zip(time, idx)]
        i_condition_points = [[t, Y2[validation_idx, i:i+1]] for t,i in zip(time, idx)]

        context = C[validation_idx]

        fi_means, fi_stds = model_predict.predict_inverse(model, time_len, context,
                                                          f_condition_points, d_x, d_y1, d_y2)
        ff_means, ff_stds = model_predict.predict_forward_forward(model, time_len, context,
                                                                   f_condition_points, d_x, d_y1, d_y2)
        ii_means, ii_stds = model_predict.predict_inverse_inverse(model, time_len, context,
                                                                  i_condition_points, d_x, d_y1, d_y2)
        if_means, if_stds = model_predict.predict_forward(model, time_len, context,
                                                          i_condition_points, d_x, d_y1, d_y2)

        if epoch_count % 200_000 == 0 and validation_idx == validation_indices[plot_id]:
            error += utils.validate_model(fi_means, fi_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=True)
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2, forward=True, plot=True)
        else:
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2,forward=True, plot=False)
            error += utils.validate_model(fi_means, fi_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=False)

        error += utils.validate_model(ii_means, ii_stds, validation_idx, demo_data, time_len, i_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=False)
        error += utils.validate_model(if_means, if_stds, validation_idx, demo_data, time_len, i_condition_points, epoch_count,d_y1, d_y2, forward=True, plot=False)

    model.train()
    return error / (len(validation_indices) * 4)


def val_only_extra(model, validation_indices, epoch_count, demo_data, d_x, d_y1, d_y2,
                   time_len=200, plot_freq=200_000):

    model.eval()
    [_, __, Y1, ___, C] = demo_data
    error = 0
    plot_id = np.random.randint(0, len(validation_indices))
    for validation_idx in validation_indices:

        time = np.linspace(0, 1, time_len)
        idx = np.random.permutation(time_len)
        idx = [0]

        time = [time[i] for i in idx]
        f_condition_points = [[t, Y1[validation_idx, i:i+1]] for t,i in zip(time, idx)]

        context = C[validation_idx]

        ff_means, ff_stds = model_predict.predict_forward_forward(model, time_len, context,
                                                                   f_condition_points, d_x, d_y1, d_y2)

        if epoch_count % plot_freq == 0 and validation_idx == validation_indices[plot_id]:
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2, forward=True, plot=True)
        else:
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2,forward=True, plot=False)

    model.train()
    return error / (len(validation_indices))


def val_features(model, validation_indices, corresponding_indices, demo_data):
    model.eval()
    [_, __, _, _, C] = demo_data
    error = 0
    for i in range(len(validation_indices)):
        validation_idx = validation_indices[i]
        val_C = C[validation_idx, 1:]
        corresponding_C = C[corresponding_indices[i], 1:]
        val_embedding = model.mlp(val_C)
        corresponding_embedding = model.mlp(corresponding_C)
        error += torch.nn.functional.mse_loss(val_embedding, corresponding_embedding)
    model.train()
    return error / (len(validation_indices))


def val_extrapolation(model, validation_indices, corresponding_indices, demo_data, d_x, d_y1, d_y2, time_len=200):
    model.eval()
    [_, __, Y1, Y2, C] = demo_data
    error = 0
    for i in range(len(validation_indices)):
        validation_idx = validation_indices[i]
        context = C[validation_idx, :]
        time = np.linspace(0, 1, time_len)
        idx = np.random.permutation(time_len)
        idx = [0]
        time = [time[i] for i in idx]
        f_condition_points = [[t, Y1[validation_idx, i:i+1]] for t,i in zip(time, idx)]

        fi_means, fi_stds = model_predict.predict_inverse(model, time_len, context,
                                                                   f_condition_points, d_x, d_y1, d_y2)
        error += torch.nn.functional.mse_loss(fi_means, Y2[corresponding_indices[i], :, :])
    model.train()
    return error / (len(validation_indices))


# =============================================================================
# NEW: dual-channel validation for robust model selection
# =============================================================================

def val_dual_channel(model, paired_val_indices, aux_val_indices, epoch_count,
                     demo_data, d_x, d_y1, d_y2, time_len=200,
                     num_seeds=16, obs_min=1, obs_max=15):
    """
    Dual-channel validation for cross-modal extrapolation training.

    Channel A (paired held-out trajectories):
        Tests the actual inference mechanism: forward observations + task
        parameter -> inverse trajectory, evaluated against ground-truth Y2.
        Uses model_predict.predict_inverse, which exercises encoder1 -> decoder2
        (the path used at test time). This is in-distribution w.r.t. task
        parameters, but it is the strongest available proxy for the OOD
        inverse-extrapolation goal, because if cross-modal transfer fails
        in-distribution it certainly fails OOD.

    Channel B (auxiliary held-out trajectories):
        Tests forward observations -> forward trajectory on OOD task parameters
        (encoder1 -> decoder1, i.e. predict_forward_forward). Measures whether
        the auxiliary pass is successfully integrating novel task parameters
        into the shared latent space. This is what `val_only_extra` already
        does, but with more seeds and trajectories.

    Each (trajectory, seed) pair samples a random number of forward
    observations from a random subset of timesteps, which collapses the
    within-checkpoint noise that single-seed / single-observation validation
    suffers from.

    Returns
    -------
    channel_a_error : float
        Mean MSE on Channel A. NaN if paired_val_indices is empty.
    channel_b_error : float
        Mean MSE on Channel B. NaN if aux_val_indices is empty.
    """
    model.eval()
    [_, __, Y1, Y2, C] = demo_data

    time_pts = np.linspace(0, 1, time_len)

    # ---- Channel A: paired held-out, inverse prediction from forward obs ----
    channel_a_error = 0.0
    channel_a_count = 0

    with torch.no_grad():
        for val_idx in paired_val_indices:
            for _ in range(num_seeds):
                n_obs = int(np.random.randint(obs_min, obs_max + 1))
                obs_idx_arr = np.random.choice(time_len, size=n_obs, replace=False)

                f_condition_points = [
                    [time_pts[t], Y1[val_idx, t:t+1]] for t in obs_idx_arr
                ]
                context = C[val_idx]

                fi_means, _ = model_predict.predict_inverse(
                    model, time_len, context, f_condition_points,
                    d_x, d_y1, d_y2
                )
                err = torch.nn.functional.mse_loss(fi_means, Y2[val_idx, :, :])
                channel_a_error += float(err.item())
                channel_a_count += 1

    channel_a_error = (channel_a_error / channel_a_count) if channel_a_count > 0 else float("nan")

    # ---- Channel B: auxiliary held-out, forward prediction from forward obs ----
    channel_b_error = 0.0
    channel_b_count = 0

    with torch.no_grad():
        for val_idx in aux_val_indices:
            for _ in range(num_seeds):
                n_obs = int(np.random.randint(obs_min, obs_max + 1))
                obs_idx_arr = np.random.choice(time_len, size=n_obs, replace=False)

                f_condition_points = [
                    [time_pts[t], Y1[val_idx, t:t+1]] for t in obs_idx_arr
                ]
                context = C[val_idx]

                ff_means, _ = model_predict.predict_forward_forward(
                    model, time_len, context, f_condition_points,
                    d_x, d_y1, d_y2
                )
                err = torch.nn.functional.mse_loss(ff_means, Y1[val_idx, :, :])
                channel_b_error += float(err.item())
                channel_b_count += 1

    channel_b_error = (channel_b_error / channel_b_count) if channel_b_count > 0 else float("nan")

    model.train()
    return channel_a_error, channel_b_error
