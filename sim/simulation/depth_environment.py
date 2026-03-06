import numpy as np
from dm_control import mjcf
import mujoco
# Import for visualization in the example
import matplotlib.pyplot as plt

class DepthImageRenderer:
    def __init__(self, pos, camera_name="top_down_view", height=224, width=224):
        """
        A class to create a simple MuJoCo scene and render depth images,
        following the patterns from the official dm_control tutorial.
        """
        self.camera_name = camera_name
        self.height = height
        self.width = width
        self.pos = pos

        
        # This is the central object from the dm_control tutorial.
        # It wraps model and data, and provides a high-level `render` method.
        self.physics = None

    def reset(self, obj):
        """
        Builds a new MJCF scene with the given object and initializes
        the dm_control Physics object.
        """
        # 1. Build the MJCF scene dynamically
        scene = self.create_empty_scene()
        obj['pos'] = [0.8, 0, 0.45] 
        #self.add_camera_to_scene(scene, self.camera_name, [0.8, 0.20, 0.55], obj['pos'])
        self.add_camera_to_scene(scene, self.camera_name, self.pos, obj['pos'])
        
        # The table is required for realistic depth and shadow rendering.
        #self.create_object(scene, "plane", [0.55, 0, 0.4], [1, 0, 0, 0], [100, 100, 0.02],
        #            [0.9, 0.9, 0.9, 1.0], name="table", static=True)
        
        #self.create_object(scene, "plane", [0.8, 0, 0.4], [1, 0, 0, 0], [0.6, 0.6, 0.02],
        #                   [0.7, 0.7, 0.7, 1.0], name="table", static=True)
        
        self.create_object(scene, obj_type=obj['type'], 
                            pos=obj['pos'], quat=obj['quat'], size=obj['size'], 
                            rgba=obj['rgba'], name=obj.get('name'), static=obj.get('static', True),
                            friction=obj.get('friction', None), density=obj.get('density', None))

        # 2. Instantiate the Physics object from the MJCF model.
        #    This is the core pattern from the tutorial. It handles creating
        #    the model, data, and renderer internally.
        xml_string = scene.to_xml_string()
        assets = scene.get_assets()
        self.physics = mjcf.Physics.from_xml_string(xml_string, assets=assets)
        
        # Let the simulation settle
        for _ in range(100):
            self.physics.step()

    def render_raw_depth(self):
        """Renders the raw depth image, including the background."""
        if self.physics is None:
            raise RuntimeError("Physics not initialized. Call reset() first.")
        
        # As per the tutorial, we call the physics.render() method with the depth flag.
        depth_map = self.physics.render(height=self.height, width=self.width, 
                                        camera_id=self.camera_name, depth=True)
        return depth_map

    def get_segmented_depth_image(self, object_name):
        """
        Renders a depth image segmented to show only one object, using the
        dm_control.mjcf.Physics object as shown in the tutorial.

        Args:
            object_name (str): The name of the geom to isolate.

        Returns:
            A NumPy array containing metric depth values. Background pixels are 0.
        """
        if self.physics is None:
            raise RuntimeError("Physics not initialized. Call reset() first.")

        # 1. Get the segmentation map using physics.render(), as shown in the tutorial.
        seg = self.physics.render(height=self.height, width=self.width,
                                  camera_id=self.camera_name, segmentation=True)
        
        # The segmentation map contains (geom_id, obj_type) in its channels. We need geom_id.
        geom_ids = seg[:, :, 0]

        # 2. Get the ID of the object of interest. The tutorial shows using name2id on the model.
        try:
            object_id = self.physics.model.name2id(object_name, 'geom')
        except mujoco.FatalError:
            print(f"Error: Geom '{object_name}' not found in the model.")
            return None

        # 3. Create a binary mask where True corresponds to our object's pixels.
        mask = (geom_ids == object_id)

        # 4. Get the depth map.
        depth_map = self.physics.render(height=self.height, width=self.width,
                                        camera_id=self.camera_name, depth=True)
        
        # 5. Convert depth from normalized [0, 1] range to metric units.
        #    This formula is used in the tutorial.
        #scene_option = self.physics.model.vis.map
        
        #near = scene_option.znear
        #far = scene_option.zfar

        #metric_depth = near / (1 - depth_map * (1 - near / far))

        # 6. Apply the mask to the metric depth map.
        #segmented_depth = metric_depth.copy()
        #segmented_depth[~mask] = 0.0  # Set all non-object pixels to 0.

        return depth_map

    # --- MJCF Helper Functions (unchanged, these are standard) ---

    def create_empty_scene(self):
        root = mjcf.RootElement()
        root.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        root.visual.headlight.ambient = [0.1, 0.1, 0.1]
        root.visual.headlight.specular = [0.0, 0.0, 0.0]
        return root

    def add_camera_to_scene(self, root, name, position, target):
        target_dummy = root.worldbody.add("body", pos=target, name=f"{name}_target")
        target_dummy.add("site", size=[0.01]*3, rgba=[1,0,0,0])
        root.worldbody.add("camera", name=name, mode="targetbody", pos=position, target=target_dummy.name)
        return root


    def create_object(self, root, obj_type, pos, quat, size, rgba,
                    name=None, static=False,
                    friction=None, solref=None, solimp=None, density=None):
        """
        Creates an object with optional, specific physics properties.
        """
        body = root.worldbody.add("body", pos=pos, quat=quat, name=name)
        
        if not static:
            body.add("joint", type="free")

        # Add the geometry, passing through any physics parameters that are not None.
        # The dm_control API will ignore any arguments that are None.
        body.add("geom",
                type=obj_type,
                size=size,
                rgba=rgba,
                name=name,
                friction=friction,
                solref=solref,
                solimp=solimp,
                contype=1,
                conaffinity=1,
                density=density if density is not None else 1000)
        return root


if __name__ == '__main__':
    # --- Example Usage ---

    # 1. Define the object we want to render.
    sphere_object = {
        'type': 'sphere',
        'quat': [1, 0, 0, 0],
        'size': [0.1],
        'rgba': [0.9, 0.1, 0.1, 1.0],
        'name': 'target_sphere',
        'static': False
    }

    # 2. Initialize the renderer.
    renderer = DepthImageRenderer()

    # 3. Reset the environment with our object. This creates the physics scene.
    renderer.reset(obj=sphere_object)

    # 4. Get the two different types of depth images.
    original_depth = renderer.render_raw_depth()
    segmented_depth = renderer.get_segmented_depth_image(object_name='target_sphere')

    # 5. Visualize the results.
    if segmented_depth is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Raw depth image (like your original)
        axes[0].imshow(original_depth, cmap='gray_r')
        axes[0].set_title("Raw Depth from physics.render()")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        # Segmented depth image (background removed)
        im = axes[1].imshow(segmented_depth, cmap='gray_r')
        axes[1].set_title("Segmented Depth (Background Removed)")
        axes[1].set_xticks([])
        axes[1].set_yticks([])
        
        fig.colorbar(im, ax=axes[1], label="Distance from camera (meters)", shrink=0.8)

        plt.suptitle("Depth Rendering using dm_control Tutorial Methods", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()