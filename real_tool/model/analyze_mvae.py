import numpy as np
import matplotlib.pyplot as plt

forward_data = np.load("real_robot_data/extrapolation20_10/forward_data.npy")[40:60,:,:-2]   # (20, 200, 9)
inverse_data = np.load("real_robot_data/extrapolation20_10/inverse_data.npy")[40:60,:,:-2]    # (20, 200, 9)

mvae_prediction = np.zeros_like(inverse_data)
mvae_prediction[0] = np.load("mvae/mvae_real_20_1_test_pred_inv_from_fwd.npy")[0]
mvae_prediction[10] = np.load("mvae/mvae_real_20_1_test_pred_inv_from_fwd.npy")[10]
mvae_prediction[1:10] = np.load("mvae/mvae_real_20_1_test_pred_inv_task_only.npy")[1:10]
mvae_prediction[11:20] = np.load("mvae/mvae_real_20_1_test_pred_inv_task_only.npy")[11:]

mvae_prediction = mvae_prediction * 360
inverse_data = inverse_data * 360

# calculate RMSE between mvae_prediction and inverse_data
#rmse_list = np.sqrt(np.mean((mvae_prediction - inverse_data) ** 2, axis=(1,2)))
#rmse = np.mean(rmse_list)
rmse = np.sqrt(np.mean((mvae_prediction - inverse_data) ** 2))
rmse_tool1 = np.sqrt(np.mean((mvae_prediction[:10] - inverse_data[:10]) ** 2))
rmse_tool2 = np.sqrt(np.mean((mvae_prediction[10:20] - inverse_data[10:20]) ** 2))

print(rmse)
print(np.std(np.sqrt(np.mean((mvae_prediction - inverse_data) ** 2, axis=(1,2))), axis=0))
print(rmse_tool1)
print(np.std(np.sqrt(np.mean((mvae_prediction[:10] - inverse_data[:10]) ** 2, axis=(1,2))), axis=0))
print(rmse_tool2)
print(np.std(np.sqrt(np.mean((mvae_prediction[10:20] - inverse_data[10:20]) ** 2, axis=(1,2))), axis=0))

# plt.figure(figsize=(8,8))
# for i in range(1):
#     plt.plot(inverse_data[i, :, 2], label='Inverse Data', color='blue')
#     plt.plot(mvae_prediction[i, :, 2], label='MVAE Prediction', color='orange')
#     plt.xlabel('Time Step')
#     plt.ylabel('Joint Angle (degrees)')
#     plt.title(f'Demo {i+1}')
#     plt.legend()
# plt.tight_layout()
# plt.show()