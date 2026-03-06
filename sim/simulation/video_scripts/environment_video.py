import collections
from copy import deepcopy
from pathlib import Path
from operator import truediv
from pydoc import classify_class_attrs
import time

import numpy as np
from dm_control import mjcf
import mujoco
# This will be used for the renderer, no longer for the interactive viewer in video mode
import mujoco.viewer
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

# A named tuple for the results of the inverse kinematics calculation.
IKResult = collections.namedtuple(
    'IKResult', ['qpos', 'err_norm', 'steps', 'success'])

class BaseXArm7Env:
    """
    An environment class for the UFactory xArm7 robot with a gripper in a MuJoCo simulation.
    This class provides methods for high-level control, such as setting joint positions
    and end-effector poses (using inverse kinematics).
    """
    def __init__(self, render_mode="gui", video_camera_name="front_view", video_fps=30, video_width=1280, video_height=720) -> None:
        """
        An environment class for the UFactory xArm7 robot with a gripper in a MuJoCo simulation.
        This class provides methods for high-level control, such as setting joint positions
        and end-effector poses (using inverse kinematics).
        
        Args:
            render_mode (str): "gui" for interactive viewing, "video" for recording frames.
            video_camera_name (str): The name of the camera to use for video recording.
            video_fps (int): The frames per second for the recorded video.
            video_width (int): The width of the video frames.
            video_height (int): The height of the video frames.
        """
        self._gripper_actuator_idx = 7
        self._gripper_norm = 255
        self._render_mode = render_mode
        self.viewer = None
        self.renderer = None # For offscreen rendering
        self._n_joints = 8
        self._init_position = [0, 0, 0, 0, 0, 0, 0, 0]

        self._joint_names = [
            "xarm7/joint1", "xarm7/joint2", "xarm7/joint3", "xarm7/joint4",
            "xarm7/joint5", "xarm7/joint6", "xarm7/joint7", "xarm7/left_driver_joint",
        ]
        
        self._ee_site = "xarm7/link_tcp"
        self.trajectory_data = []
        
        # Video recording attributes
        self.video_frames = []
        self.video_camera_name = video_camera_name
        self._video_fps = video_fps
        self.video_width = video_width
        self.video_height = video_height
        self._last_frame_time = -1
        
        self.reset()
    
    def reset(self, objects=None):
        """
        Resets the simulation to the initial state. Reloads the model and data.
        """
        if hasattr(self, "model"): del self.model
        if hasattr(self, "data"): del self.data
        self.close() # Clean up rendering resources before reloading

        self.trajectory_data = []
        self.video_frames = []
        self._last_frame_time = -1

        # Build the scene
        scene = self.create_empty_scene()
        self.add_camera_to_scene(scene, "front_view", [1.1, 0., 1.75], [0.55, 0, 0.9])
        self.add_camera_to_scene(scene, "top_down_view", [0.7, 0., 2.5], [0.55, 0, 0])
        self.create_base(scene, [0.1, 0, 0.45])

        self.create_object(scene, "plane", [0.55, 0, 0.8], [1,0,0,0], [0.35, 0.4, 0.02], [0.9,0.9,0.9,1.0], name="table", static=True)
        
        self.create_object(scene, "box", [0.2, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table1", static=True)
        self.create_object(scene, "box", [0.9, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table2", static=True)
        self.create_object(scene, "box", [0.55, 0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table3", static=True)
        self.create_object(scene, "box", [0.55, -0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table4", static=True)
        
        scene.find("site", "attachment_site").attach(self.create_xarm7())

        if objects is not None:
            for obj in objects:
                # ... (object creation logic as before) ...
                 if obj['type'] == "hex_prism":
                    mesh_asset_name = obj.get('name', 'hex_prism') + "_asset"
                    scene.asset.add('mesh', name=mesh_asset_name, file='hex_prism.stl', scale=obj['size'])
                    body = scene.worldbody.add("body", pos=obj['pos'], quat=obj['quat'], name=obj['name'])
                    body.add("joint", type="free")
                    body.add("geom", type='mesh', mesh=mesh_asset_name, rgba=obj['rgba'],
                             name=obj.get('name', 'hex_prism_geom'), friction=obj.get('friction', [1.0, 0.5, 0.5]),
                             contype=1, conaffinity=1, density=obj.get('density', 1000))
                 else:
                    self.create_object(scene, obj_type=obj['type'], pos=obj['pos'], quat=obj['quat'],
                                       size=obj['size'], rgba=obj['rgba'], name=obj.get('name'),
                                       static=obj.get('static', False), friction=obj.get('friction', None),
                                       density=obj.get('density', None))

        xml_string = scene.to_xml_string()
        assets = scene.get_assets()
        
        self.model = mujoco.MjModel.from_xml_string(xml_string, assets=assets)
        self.data = mujoco.MjData(self.model)

        self._joint_qpos_idxs = [self.model.joint(x).qposadr[0] for x in self._joint_names]
        self._actuator_names = [f"xarm7/act{i+1}" for i in range(7)] + ["xarm7/gripper"]
        self._joint_actuator_idxs = [self.model.actuator(name).id for name in self._actuator_names]
        
        if self._render_mode == "gui":
            # Lazy load viewer for faster headless operation
            import mujoco_viewer
            self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
            self.viewer.cam.fixedcamid = mujoco.mj_cameraNameToId(self.model, "front_view")
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        elif self._render_mode == "video":
            # Use the high-level renderer for safe offscreen rendering
            self.renderer = mujoco.Renderer(self.model, height=self.video_height, width=self.video_width)
        
        for i in range(len(self._init_position)):
            self.data.ctrl[self._joint_actuator_idxs[i]] = self._init_position[i]
            
        mujoco.mj_step(self.model, self.data, nstep=1000)
        self._t = 0
        return scene

    def close(self):
        """Properly closes and releases rendering resources."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def _step(self, n_steps=1):
        """Advances the simulation by n_steps and renders if needed."""
        mujoco.mj_step(self.model, self.data, nstep=n_steps)
        
        if self._render_mode == "gui":
            self.viewer.render()
        elif self._render_mode == "video":
            time_until_next_frame = 1.0 / self._video_fps
            if (self.data.time - self._last_frame_time) >= time_until_next_frame:
                self.renderer.update_scene(self.data, camera=self.video_camera_name)
                pixels = self.renderer.render()
                self.video_frames.append(pixels)
                self._last_frame_time = self.data.time

    def save_video(self, file_path, fps=None):
        """Saves the recorded frames as a video file."""
        if self._render_mode != "video":
            print("Warning: Video recording was not enabled. No video to save.")
            return
        if not self.video_frames:
            print("Warning: No frames were recorded. Cannot save video.")
            return
        if fps is None: fps = self._video_fps
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import imageio
            print(f"Saving video with {len(self.video_frames)} frames to {file_path} at {fps} FPS...")
            imageio.mimsave(file_path, self.video_frames, fps=fps)
            print("Video saved successfully.")
        except ImportError:
            print("Error: `imageio` and `imageio-ffmpeg` are required. Install with: pip install imageio[ffmpeg]")
    
    # ... (All other methods like _get_joint_position, _set_ee_pose, etc. remain unchanged) ...
    def _record_current_state(self):
        """A helper function to get the current state and append it to our log."""
        if not hasattr(self, 'trajectory_data'):
            self.trajectory_data = []
            
        ee_pos, ee_quat = self._get_ee_pose()
        joint_pos = self._get_joint_position()
        
        state = {
            'time': self.data.time,
            'joint_positions': joint_pos.copy(),
            'ee_position': ee_pos.copy(),
            'ee_orientation_quat': ee_quat.copy()
        }
        self.trajectory_data.append(state)

    def _create_scene_with_object(self, obj_type, pos, quat, size, rgba, name=None, static=False):
        return self.create_tabletop_scene_for_xarm_with_object(
            obj_type=obj_type, pos=pos, quat=quat, size=size, rgba=rgba, name=name, static=static
        )

    def _create_scene(self):
        """Creates the full tabletop scene with the xArm7 robot."""
        return self.create_tabletop_scene_for_xarm()

    def _get_joint_position(self):
        """Gets the current joint positions, with the gripper normalized to [0, 1]."""
        position = np.zeros(self._n_joints)
        for idx in range(self._n_joints):
            position[idx] = self.data.qpos[self._joint_qpos_idxs[idx]]
            if idx == self._gripper_actuator_idx:
                position[idx] /= self._gripper_norm
        return position

    def _set_joint_position(self, position_dict, max_iters=2000, threshold=0.05):
        """Sets the target joint positions via the position controllers."""
        for joint_idx, target_pos in position_dict.items():
            actuator_idx = self._joint_actuator_idxs[joint_idx]
            if joint_idx == self._gripper_actuator_idx:
                self.data.ctrl[actuator_idx] = target_pos * self._gripper_norm
            else:
                self.data.ctrl[actuator_idx] = target_pos

        for it in range(max_iters):
            self._step()
            if it % 100 == 0:
                self._record_current_state()
            current_position = self._get_joint_position()
            max_error = 0
            for joint_idx, target_pos in position_dict.items():
                error = abs(current_position[joint_idx] - target_pos)
                if error > max_error:
                    max_error = error
            if max_error <= threshold:
                break

    def open_gripper(self):
        """Fully opens the gripper."""
        self._set_joint_position({self._gripper_actuator_idx: 0.0})

    def close_gripper(self):
        """Fully closes the gripper."""
        self._set_joint_position({self._gripper_actuator_idx: 1.0})

    def _set_gripper_position(self, position):
        """Fully closes the gripper."""
        self._set_joint_position({self._gripper_actuator_idx: position})

    def _get_ee_pose(self):
        """Gets the current end-effector pose (position and quaternion)."""
        ee_position = self.data.site(self._ee_site).xpos
        ee_rotation_mat = self.data.site(self._ee_site).xmat
        ee_orientation_quat = np.zeros(4)
        mujoco.mju_mat2Quat(ee_orientation_quat, ee_rotation_mat)
        return ee_position, ee_orientation_quat

    def _set_ee_pose(self, position, orientation_quat=None, max_iters=2000, threshold=0.01):
        """
        Sets the target end-effector pose using inverse kinematics.
        """
        ik_result = self.qpos_from_site_pose(
            self.model, self.data, self._ee_site,
            target_pos=position, target_quat=orientation_quat,
            joint_names=self._joint_names[:-1]
        )
        
        if not ik_result.success:
            print(f"IK failed to find a solution. Error: {ik_result.err_norm:.4f}")
            return
            
        target_qpos = {i: ik_result.qpos[q_idx] for i, q_idx in enumerate(self._joint_qpos_idxs[:-1])}

        for it in range(max_iters):
            for joint_idx, q_val in target_qpos.items():
                self.data.ctrl[self._joint_actuator_idxs[joint_idx]] = q_val
            
            self._step()
            
            curr_pos, curr_quat = self._get_ee_pose()
            pos_error = np.linalg.norm(position - curr_pos)
            
            rot_error = 0
            if orientation_quat is not None:
                neg_curr_quat = np.zeros(4)
                mujoco.mju_negQuat(neg_curr_quat, curr_quat)
                error_quat = np.zeros(4)
                mujoco.mju_mulQuat(error_quat, orientation_quat, neg_curr_quat)
                error_vel = np.zeros(3)
                mujoco.mju_quat2Vel(error_vel, error_quat, 1)
                rot_error = np.linalg.norm(error_vel)
            
            if (pos_error + rot_error) < threshold:
                break

    def _set_ee_in_cartesian(self, position, rotation_euler=None, n_splits=30):
        """
        Moves the end-effector linearly in Cartesian space to a target pose.
        """
        ee_position, ee_orientation = self._get_ee_pose()
        
        position_traj = np.linspace(ee_position, position, n_splits)
        
        if rotation_euler is not None:
            target_orientation = R.from_euler("xyz", rotation_euler, degrees=True).as_quat()
            r = R.from_quat([ee_orientation, target_orientation])
            slerp = Slerp([0, 1], r)
            orientation_traj = slerp(np.linspace(0, 1, n_splits)).as_quat()
        else:
            orientation_traj = [ee_orientation] * n_splits

        self._follow_ee_trajectory(position_traj, orientation_traj)

    def _follow_ee_trajectory(self, position_traj, orientation_traj):
        """Executes a pre-computed trajectory of poses."""
        for pos, orient in zip(position_traj, orientation_traj):
            self._set_ee_pose(pos, orientation_quat=orient, max_iters=100, threshold=0.01)
            self._record_current_state()

    def _wait_for_stable_state(self, iters=1000):
        """
        Waits until the robot reaches a stable state.
        """
        for _ in range(iters):
            if _ % 100 == 0:
                self._record_current_state()
            self._step()

    def create_xarm7(self):
        """Loads the xArm7 model from its XML file."""

        xml_paths = [
            Path(__file__).parent.parent.parent / "xml/xarm7/xarm7.xml",
            Path(__file__).parent.parent / "xml/xarm7/xarm7.xml",
            Path(__file__).parent / "xml/xarm7/xarm7.xml",
        ]
        xml_path = None
        for path in xml_paths:
            if path.exists():
                xml_path = path
                break
        if xml_path is None:
            raise FileNotFoundError("Could not find xarm7.xml in any of the expected locations.")
        
        robot = mjcf.from_path(xml_path)
        return robot

    def create_tabletop_scene_for_xarm_with_object(self, obj_type, pos, quat, size, rgba, name=None, static=False):
        """Creates a tabletop scene and attaches the xArm7 robot to it."""
        scene = self.create_empty_scene()
        self.add_camera_to_scene(scene, "top_down_view", [0.7, 0., 2.5], [0.7, 0, 0])
        self.add_camera_to_scene(scene, "front_view", [2.0, 0., 1.5], [0, 0, 1])
        self.create_base(scene, [0, 0, 0.45])

        self.create_object(scene, "plane", [0.55, 0, 0.8], [1, 0, 0, 0], [0.35, 0.4, 0.02],
                    [0.9, 0.9, 0.9, 1.0], name="table", static=True)
        self.create_object(scene, "box", [0.2, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table1", static=True)
        self.create_object(scene, "box", [0.9, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table2", static=True)
        self.create_object(scene, "box", [0.55, 0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table3", static=True)
        self.create_object(scene, "box", [0.55, -0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table4", static=True)
        
        self.create_object(scene, obj_type=obj_type, pos=pos, quat=quat,
                    size=size, rgba=rgba, name=name, static=static)
        scene.find("site", "attachment_site").attach(self.create_xarm7())
        return scene

    def create_tabletop_scene_for_xarm(self):
        """Creates a tabletop scene and attaches the xArm7 robot to it."""
        scene = self.create_empty_scene()
        self.add_camera_to_scene(scene, "top_down_view", [0.7, 0., 2.5], [0.7, 0, 0])
        self.add_camera_to_scene(scene, "front_view", [2.0, 0., 1.5], [0, 0, 1])
        self.create_base(scene, [0, 0, 0.45])
        self.create_object(scene, "plane", [0.55, 0, 0.8], [1, 0, 0, 0], [0.35, 0.4, 0.02],
                    [0.9, 0.9, 0.9, 1.0], name="table", static=True)
        self.create_object(scene, "box", [0.2, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table1", static=True)
        self.create_object(scene, "box", [0.9, 0, 0.84], [1, 0, 0, 0],
                    size=[0.01, 0.4, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table2", static=True)
        self.create_object(scene, "box", [0.55, 0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table3", static=True)
        self.create_object(scene, "box", [0.55, -0.4, 0.84], [1, 0, 0, 0],
                    size=[0.35, 0.01, 0.06], rgba=[0.9, 0.9, 0.9, 1.0], name="table4", static=True)
        scene.find("site", "attachment_site").attach(self.create_xarm7())
        return scene

    # MODIFIED create_empty_scene method
    def create_empty_scene(self):
        root = mjcf.RootElement()
        
        # --- FIX: Set the offscreen buffer size in the model's visual options ---
        # This must be large enough for the desired video dimensions.
        getattr(root.visual, "global").offwidth = self.video_width
        getattr(root.visual, "global").offheight = self.video_height
        # --- END FIX ---
        
        root.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        root.visual.headlight.ambient = [0.1, 0.1, 0.1]
        root.visual.headlight.specular = [0.0, 0.0, 0.0]
        root.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]
        getattr(root.visual, "global").azimuth = 120
        getattr(root.visual, "global").elevation = -20
        root.asset.add("texture", type="skybox", builtin="gradient", rgb1=[0.3, 0.5, 0.7],
                    rgb2=[0, 0, 0], width="512", height="3072")
        return root

    def create_base(self, root, position, rgba=[0.5, 0.5, 0.5, 1.0]):
        body = root.worldbody.add("body", pos=position, name="robot_base")
        body.add("geom", type="box", size=[0.1, 0.1, position[2]], rgba=rgba, name="base_geom")
        body.add("site", pos=[0, 0, position[2]], name="attachment_site")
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
    
    def get_object_position(sefl, data, name):
        """
        Returns the position of an object in the scene.
        """
        return data.body(name).xpos
    
    def create_composite_cone(self, root, base_pos, height, base_radius,
                          num_slices, rgba, name=None, density=1000, friction=None):
        cone_body = root.worldbody.add('body', name=name, pos=base_pos)
        cone_body.add('joint', type='free')
        slice_height = height / num_slices
        for i in range(num_slices):
            slice_radius = base_radius * (num_slices - i) / num_slices
            slice_pos_z = (i * slice_height) + (slice_height / 2.0)
            cone_body.add('geom', type='cylinder', pos=[0, 0, slice_pos_z],
                        size=[slice_radius, slice_height / 2.0],
                        rgba=rgba, density=density, friction=friction)
        return root

    def create_composite_sq_pyramid(self, root, base_pos, height, base_width,
                                    num_slices, rgba, name=None, density=1000, friction=None):
        pyramid_body = root.worldbody.add('body', name=name, pos=base_pos)
        pyramid_body.add('joint', type='free')
        slice_height = height / num_slices
        for i in range(num_slices):
            slice_width = base_width * (num_slices - i) / num_slices
            slice_pos_z = (i * slice_height) + (slice_height / 2.0)
            pyramid_body.add('geom', type='box', pos=[0, 0, slice_pos_z],
                            size=[slice_width / 2.0, slice_width / 2.0, slice_height / 2.0],
                            rgba=rgba, density=density, friction=friction)
        return pyramid_body

    def qpos_from_site_pose(self, model, data, site_name, target_pos=None, target_quat=None, joint_names=None,
                            tol=1e-14, rot_weight=2.0, regularization_threshold=0.1,
                            regularization_strength=3e-2, max_update_norm=2.0,
                            progress_thresh=20.0, max_steps=100, inplace=False):
        dtype = data.qpos.dtype
        if target_pos is not None and target_quat is not None:
            jac = np.empty((6, model.nv), dtype=dtype)
            err = np.empty(6, dtype=dtype)
            jac_pos, jac_rot = jac[:3], jac[3:]
            err_pos, err_rot = err[:3], err[3:]
        else:
            jac = np.empty((3, model.nv), dtype=dtype)
            err = np.empty(3, dtype=dtype)
            if target_pos is not None: jac_pos, jac_rot, err_pos, err_rot = jac, None, err, None
            elif target_quat is not None: jac_pos, jac_rot, err_pos, err_rot = None, jac, None, err
            else: raise ValueError("At least one of `target_pos` or `target_quat` must be specified.")
        update_nv = np.zeros(model.nv, dtype=dtype)
        if target_quat is not None:
            site_xquat = np.empty(4, dtype=dtype)
            neg_site_xquat = np.empty(4, dtype=dtype)
            err_rot_quat = np.empty(4, dtype=dtype)
        if not inplace: data = deepcopy(data)
        mujoco.mj_fwdPosition(model, data)
        site_id = model.site(site_name).id
        if joint_names is None: dof_indices = slice(None)
        elif isinstance(joint_names, (list, np.ndarray, tuple)):
            dof_indices = [model.joint(name).id for name in joint_names]
        else: raise ValueError(f"`joint_names` must be either None, a list, a tuple, or a numpy array; got {type(joint_names)}.")
        success = False
        for steps in range(max_steps):
            err_norm = 0.0
            if target_pos is not None:
                err_pos[:] = target_pos - data.site(site_name).xpos
                err_norm += np.linalg.norm(err_pos)
            if target_quat is not None:
                mujoco.mju_mat2Quat(site_xquat, data.site(site_name).xmat)
                mujoco.mju_negQuat(neg_site_xquat, site_xquat)
                mujoco.mju_mulQuat(err_rot_quat, target_quat, neg_site_xquat)
                mujoco.mju_quat2Vel(err_rot, err_rot_quat, 1)
                err_norm += np.linalg.norm(err_rot) * rot_weight
            if err_norm < tol:
                success = True
                break
            else:
                mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
                jac_joints = jac[:, dof_indices]
                reg_strength = regularization_strength if err_norm > regularization_threshold else 0.0
                update_joints = self.nullspace_method(jac_joints, err, regularization_strength=reg_strength)
                update_norm = np.linalg.norm(update_joints)
            progress_criterion = err_norm / update_norm
            if progress_criterion > progress_thresh: break
            if update_norm > max_update_norm: update_joints *= max_update_norm / update_norm
            update_nv[dof_indices] = update_joints
            mujoco.mj_integratePos(model, data.qpos, update_nv, 1)
            mujoco.mj_fwdPosition(model, data)
        qpos = data.qpos.copy() if not inplace else data.qpos
        return IKResult(qpos, err_norm, steps, success)

    def nullspace_method(self, jac_joints, delta, regularization_strength=0.0):
        hess_approx = jac_joints.T.dot(jac_joints)
        joint_delta = jac_joints.T.dot(delta)
        if regularization_strength > 0:
            hess_approx += np.eye(hess_approx.shape[0]) * regularization_strength
            return np.linalg.solve(hess_approx, joint_delta)
        else:
            return np.linalg.lstsq(hess_approx, joint_delta, rcond=-1)[0]


if __name__ == '__main__':
    print("here")
    env = BaseXArm7Env(render_mode="video", video_camera_name="front_view")
    print("here2")

    objects_to_load = [
        {'type': 'box', 'pos': [0.5, 0.1, 0.82], 'quat': [1,0,0,0], 'size': [0.02, 0.02, 0.02], 'rgba': [1,0,0,1], 'name': 'red_cube'},
        {'type': 'box', 'pos': [0.5, -0.1, 0.82], 'quat': [1,0,0,0], 'size': [0.02, 0.02, 0.02], 'rgba': [0,1,0,1], 'name': 'green_cube'},
    ]
    env.reset(objects=objects_to_load)

    target_rot = [0, 180, 0]
    hover_pos_red = [0.5, 0.1, 0.88]
    grasp_pos_red = [0.5, 0.1, 0.82]
    lift_pos = [0.5, 0.1, 0.95]
    hover_pos_green = [0.5, -0.1, 0.95]
    place_pos = [0.5, -0.1, 0.86]

    env._set_ee_in_cartesian(hover_pos_red, rotation_euler=target_rot)
    env._set_ee_in_cartesian(grasp_pos_red, rotation_euler=target_rot)
    env.close_gripper()
    env._wait_for_stable_state(iters=1000)

    env._set_ee_in_cartesian(lift_pos, rotation_euler=target_rot)
    env._set_ee_in_cartesian(hover_pos_green, rotation_euler=target_rot)
    env._set_ee_in_cartesian(place_pos, rotation_euler=target_rot)
    
    env.open_gripper()
    env._wait_for_stable_state(iters=1500)

    env._set_ee_in_cartesian([0.4, 0.0, 1.0], rotation_euler=target_rot)
    env._wait_for_stable_state(iters=1000)

    env.save_video("videos/xarm_pick_and_place.mp4", fps=30)
    env.close()