import matplotlib.pyplot as plt
import numpy as np

forward_data = np.load("pre_data/forward_data.npy")[:] # N, 200, 8
inverse_data = np.load("pre_data/inverse_data.npy")

print("Forward data shape:", forward_data.shape)
print("Inverse data shape:", inverse_data.shape)

# for forward, plot all trajectories, each dim in subplots
fig, axes = plt.subplots(4, 2, figsize=(12, 16))
axes = axes.flatten()
for i in range(8):
    for traj in inverse_data:
        axes[i].plot(traj[:, i], alpha=0.5, c='blue')
    axes[i].set_title(f"Forward Trajectories - Dim {i+1}")
plt.tight_layout()
plt.savefig("forward_trajectories.png")
print("Saved forward trajectories plot as forward_trajectories.png")
