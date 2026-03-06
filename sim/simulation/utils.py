from . import depth_environment
import matplotlib.pyplot as plt
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R

def get_high_level_context_data(objects, normalization_values):
    obj = objects[0]
    high_level_context_data = []
    context = []
    context.extend(obj['size'])  # Add size
    context.extend(R.from_quat(obj['quat']).as_euler('xyz', degrees=False).tolist())  # Convert to radians and scale
    context.append(obj['pos'][1])  # Add y position
    high_level_context_data.append(context)
    high_level_context_data = np.array(high_level_context_data)
    for dim in range(high_level_context_data.shape[1]):
        min_dim = normalization_values['context'][dim]['min']
        max_dim = normalization_values['context'][dim]['max']
        if max_dim - min_dim == 0:
            high_level_context_data[:, dim] = 0.0
        else:
            high_level_context_data[:, dim] = (high_level_context_data[:, dim] - min_dim) / (max_dim - min_dim)
    return high_level_context_data


def get_context_data(object, plot=False):
    renderer = depth_environment.DepthImageRenderer()
    # 3. Reset the environment with our object
    renderer.reset(obj=object)

    # 4. Get the two different types of depth images
    original_depth = renderer.render_raw_depth()
    segmented_depth = renderer.get_segmented_depth_image(object_name='obj')

    non_zero_depths = segmented_depth[segmented_depth > 0]

    # 2. Find the min and max of ONLY these values
    min_val = 0.012311461
    max_val = 0.014115443

    # 3. Apply the normalization formula to just the non-zero pixels
    # This scales them to a range of [0.0, 1.0]
    segmented_depth[segmented_depth > 0] = (non_zero_depths - min_val) / (max_val - min_val)

    # 4. Scale to [0, 255] and cast to an 8-bit integer
    normalized_image = (segmented_depth * 255).astype(np.uint8)

    normalized_image = normalized_image.flatten()
    normalized_image = normalized_image.reshape(75, 75)  # Reshape to the original dimensions

    # 5. Visualize the results
    if segmented_depth is not None and plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Original Image (with background)
        axes[0].imshow(original_depth, cmap='gray_r')
        axes[0].set_title("Original Raw Depth Image")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        # Segmented Image (background removed)
        im = axes[1].imshow(segmented_depth, cmap='gray_r')
        axes[1].set_title("Segmented Depth Image (Background Removed)")
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        
        # Add a colorbar to show the metric depth values
        fig.colorbar(im, ax=axes[1], label="Distance from camera (meters)", shrink=0.8)

        plt.tight_layout()
        plt.suptitle("Comparing Raw vs. Segmented Depth Rendering", fontsize=16)
        fig.subplots_adjust(top=0.9) # Adjust for suptitle
        plt.show()
    
    context_data = []
    context_data.extend(object['pos'][:2])
    context_data.extend((normalized_image.flatten() / 255.0).tolist())  # Normalize to [0, 1]
    return torch.tensor(context_data, dtype=torch.float32).unsqueeze(0)
