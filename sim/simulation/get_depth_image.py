from locale import normalize
from depth_environment import DepthImageRenderer
import matplotlib.pyplot as plt
from scipy.ndimage import sobel
import numpy as np

mode_bit = 0
MODE = "rgb_array" if mode_bit == 0 else "gui"
my_object = {
        "type": "cylinder",
        "size": [0.05, 0.05, 0.1],  # radius, radius, height
        "rgba": [1, 0, 0, 1],
        "name": "red_ball"
    }

if MODE == "rgb_array":
    # --- USAGE 1: Get a depth image (offscreen) ---
    renderer = DepthImageRenderer(camera_name="top_down_view", height=480, width=640, render_mode=MODE)
    renderer.reset(obj=my_object)
    depth_frame = renderer.render()

    normalized_depth_frame = depth_frame.copy()
    # Normalize the depth values to the range [0, 1]
    normalized_depth_frame -= normalized_depth_frame.min()
    normalized_depth_frame /= normalized_depth_frame.max() 

    # Scale to [0, 255] for visualization
    depth_frame = (normalized_depth_frame * 255).astype(np.uint8)

    print("Depth frame shape:", depth_frame.shape)
    print("Depth frame data type:", depth_frame.dtype)

    # The 'depth_frame' is a numpy array with depth values. You can visualize it.
    plt.imshow(depth_frame, cmap='gray')
    plt.title("Rendered Depth Image")
    plt.show()

elif MODE == "gui":
    # --- USAGE 2: Start a GUI viewer ---
    renderer = DepthImageRenderer(camera_name="top_down_view", height=480, width=640, render_mode=MODE)
    renderer.reset(obj=my_object)

    # Start the viewer loop
    while True:
        renderer.render()