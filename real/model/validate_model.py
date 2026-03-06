import numpy as np
from . import utils
from . import model_predict

def val(model, validation_indices, epoch_count, demo_data, d_x, d_y1, d_y2, d_param, time_len=200):

    [_, __, Y1, Y2, C] = demo_data
    error = 0
    plot_id = np.random.randint(0, len(validation_indices))
    for validation_idx in validation_indices:
        error = 0
        time = np.linspace(0, 1, time_len)
        # permute time
        idx = np.random.permutation(time_len)
        
        #idx = idx[:3]
        idx = [0]

        time = [time[i] for i in idx]
        f_condition_points = [[t, Y1[validation_idx, i:i+1]] for t,i in zip(time, idx)]
        i_condition_points = [[t, Y2[validation_idx, i:i+1]] for t,i in zip(time, idx)]
        context = C[0 if validation_idx < 20 else (1 if validation_idx < 40 else (2 if validation_idx < 41 else 3))]

        fi_means, fi_stds = model_predict.predict_inverse(model, time_len, context,
                                                          f_condition_points, d_x, d_y1, d_y2)
        ff_means, ff_stds = model_predict.predict_forward_forward(model, time_len, context,
                                                                   f_condition_points, d_x, d_y1, d_y2)
        ii_means, ii_stds = model_predict.predict_inverse_inverse(model, time_len, context, 
                                                                  i_condition_points, d_x, d_y1, d_y2)
        if_means, if_stds = model_predict.predict_forward(model, time_len, context,
                                                          i_condition_points, d_x, d_y1, d_y2)

        if epoch_count % 5000 == 0 and validation_idx == validation_indices[plot_id]:
            error += utils.validate_model(fi_means, fi_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=True)
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2, forward=True, plot=True)
        else:
            error += utils.validate_model(ff_means, ff_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count, d_y1, d_y2,forward=True, plot=False)
            error += utils.validate_model(fi_means, fi_stds, validation_idx, demo_data, time_len, f_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=False)

        error += utils.validate_model(ii_means, ii_stds, validation_idx, demo_data, time_len, i_condition_points, epoch_count,d_y1, d_y2, forward=False, plot=False)
        error += utils.validate_model(if_means, if_stds, validation_idx, demo_data, time_len, i_condition_points, epoch_count,d_y1, d_y2, forward=True, plot=False)
    
    return error / (len(validation_indices) * 4)  # average error over all validation indices and both forward and inverse predictions
