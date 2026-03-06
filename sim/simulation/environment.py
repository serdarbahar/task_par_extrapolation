import collections
from copy import deepcopy
from operator import truediv
from pydoc import classify_class_attrs
import time

from pathlib import Path
import numpy as np
from dm_control import mjcf
import mujoco
import mujoco_viewer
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
    # CORRECTED __init__ method
    def __init__(self, render_mode="gui") -> None:
        """
        An environment class for the UFactory xArm7 robot with a gripper in a MuJoCo simulation.
        This class provides methods for high-level control, such as setting joint positions
        and end-effector poses (using inverse kinematics).
        """
        # Gripper is the 8th actuator (index 7)
        self._gripper_actuator_idx = 7
        # The joint range of the gripper driver is [0, 0.85]. We use the max value for normalization.
        self._gripper_norm = 255
        self._render_mode = render_mode
        self.viewer = None
        # 7 arm joints + 1 gripper actuator
        self._n_joints = 8
        # A stable "ready" pose for the arm. Last value is gripper (0=closed).
        self._init_position = [0, 0, 0, 0, 0, 0, 0, 0]

        # Names of the controllable joints in the MJCF model.
        self._joint_names = [
            "xarm7/joint1",
            "xarm7/joint2",
            "xarm7/joint3",
            "xarm7/joint4",
            "xarm7/joint5",
            "xarm7/joint6",
            "xarm7/joint7",
            "xarm7/left_driver_joint",  # This actuator controls the entire gripper mechanism
        ]
        
        # Site name for the end-effector, used for IK.
        self._ee_site = "xarm7/link_tcp"

        # Trajectory data for logging.
        self.trajectory_data = []
        
        # FIX: The lines defining _joint_qpos_idxs and _joint_actuator_idxs have been moved to reset()
        
        # Start the simulation.
        self.reset()
    
    # CORRECTED reset method
    def reset(self, objects=None):
        """
        Resets the simulation to the initial state. Reloads the model and data.
        """
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "data"):
            del self.data
        if self.viewer is not None: # and self.viewer.is_running():
            self.viewer.close()

        self.trajectory_data = []  # Reset trajectory data

        # Load the scene and its assets.
        #scene = self._create_scene()
        scene = self.create_empty_scene()
        self.add_camera_to_scene(scene, "front_view", [1.1, 0., 1.75], [0, 0, 0])
        self.add_camera_to_scene(scene, "top_down_view", [0.7, 0., 2.5], [0.55, 0, 0])
        self.create_base(scene, [0.1, 0, 0.45]) # Base is centered at z=0.45, so its top is at z=0.9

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

        if objects is not None:
            for obj in objects:
                if obj['type'] == "hex_prism":
                    # 1. Declare the asset first.
                    # We create a unique name for the mesh asset to avoid potential conflicts.
                    mesh_asset_name = obj.get('name', 'hex_prism') + "_asset"
                    scene.asset.add('mesh', name=mesh_asset_name, file='hex_prism.stl', scale=obj['size'])

                    # 2. Create the body.
                    body = scene.worldbody.add("body", pos=obj['pos'], quat=obj['quat'], name=obj['name'])
                    body.add("joint", type="free")

                    # 3. Add the geom, referencing the asset name.
                    body.add("geom",
                            type='mesh',
                            mesh=mesh_asset_name,  # Reference the declared asset
                            rgba=obj['rgba'],
                            name=obj.get('name', 'hex_prism_geom'),
                            friction=obj.get('friction', [1.0, 0.5, 0.5]),
                            #solref=obj.get('solref', [0.1, 1]),
                            #solimp=obj.get('solimp', [0.9, 0.95, 0.001]),
                            contype=1,
                            conaffinity=1,
                            density=obj.get('density', 1000)
                            )
                # box, cylinder, sphere
                else:
                    self.create_object(scene, obj_type=obj['type'], 
                            pos=obj['pos'], quat=obj['quat'], size=obj['size'], 
                            rgba=obj['rgba'], name=obj.get('name'), static=obj.get('static', False),
                            friction=obj.get('friction', None), density=obj.get('density', None))

        xml_string = scene.to_xml_string()
        assets = scene.get_assets()
        
        self.model = mujoco.MjModel.from_xml_string(xml_string, assets=assets)
        self.data = mujoco.MjData(self.model)

        # FIX: Moved attribute creation here. Now they are created *after* the model is loaded.
        # Get the memory addresses for faster access.
        self._joint_qpos_idxs = [self.model.joint(x).qposadr[0] for x in self._joint_names]
        self._actuator_names = ["xarm7/act1", "xarm7/act2", "xarm7/act3", 
                                "xarm7/act4", "xarm7/act5", "xarm7/act6", 
                                "xarm7/act7", "xarm7/gripper"]
        self._joint_actuator_idxs = [self.model.actuator(name).id for name in self._actuator_names]
        
        # Setup the viewer if in GUI mode.
        if self._render_mode == "gui":
            self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
            self.viewer.cam.fixedcamid = 0
            self.viewer.cam.type = 2
            self.viewer._render_every_frame = True # Render each step for smoother viz
            self.viewer._run_speed = 1
        
        # Set the initial joint positions using the controllers.
        # This now works because _joint_actuator_idxs was just created.
        for i in range(len(self._init_position)):
            self.data.ctrl[self._joint_actuator_idxs[i]] = self._init_position[i]
            
        # Step the simulation for a bit to let the robot settle into the initial pose.
        mujoco.mj_step(self.model, self.data, nstep=1000)
        self._t = 0

        return scene
    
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

    def _step(self, n_steps=1):
        """Advances the simulation by n_steps."""
        mujoco.mj_step(self.model, self.data, nstep=n_steps)
        if self._render_mode == "gui":
            self.viewer.render()

    def _get_joint_position(self):
        """Gets the current joint positions, with the gripper normalized to [0, 1]."""
        position = np.zeros(self._n_joints)
        for idx in range(self._n_joints):
            position[idx] = self.data.qpos[self._joint_qpos_idxs[idx]]
            if idx == self._gripper_actuator_idx:
                # Normalize gripper position to be between 0 (closed) and 1 (open)
                position[idx] /= self._gripper_norm
                
        return position

    def _set_joint_position(self, position_dict, max_iters=2000, threshold=0.05):
        """Sets the target joint positions via the position controllers."""
        for joint_idx, target_pos in position_dict.items():
            actuator_idx = self._joint_actuator_idxs[joint_idx]
            if joint_idx == self._gripper_actuator_idx:
                # Scale normalized gripper command [0,1] to actual joint range [0, 0.85]
                self.data.ctrl[actuator_idx] = target_pos * self._gripper_norm
            else:
                self.data.ctrl[actuator_idx] = target_pos

        # Loop until the robot reaches the target configuration.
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
        The control loop runs until the pose error is within the threshold.
        """
        # Get the IK solution for the arm joints (excluding the gripper).
        ik_result = self.qpos_from_site_pose(
            self.model, self.data, self._ee_site,
            target_pos=position, target_quat=orientation_quat,
            joint_names=self._joint_names[:-1]
        )
        
        if not ik_result.success:
            print(f"IK failed to find a solution. Error: {ik_result.err_norm:.4f}")
            return
            
        target_qpos = {i: ik_result.qpos[q_idx] for i, q_idx in enumerate(self._joint_qpos_idxs[:-1])}

        # Control loop to reach the target pose.
        for it in range(max_iters):
            # Apply the target joint positions to the actuators.
            for joint_idx, q_val in target_qpos.items():
                self.data.ctrl[self._joint_actuator_idxs[joint_idx]] = q_val
            
            self._step()
            
            # Check for convergence.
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
            
            total_error = pos_error + rot_error
            if total_error < threshold:
                break

    def _set_ee_in_cartesian(self, position, rotation_euler=None, n_splits=30):
        """
        Moves the end-effector linearly in Cartesian space to a target pose.
        """
        ee_position, ee_orientation = self._get_ee_pose()
        
        # Create a linear trajectory for position.
        position_traj = np.linspace(ee_position, position, n_splits)
        
        # Create a slerp trajectory for orientation if specified.
        if rotation_euler is not None:
            target_orientation = R.from_euler("xyz", rotation_euler, degrees=True).as_quat()
            r = R.from_quat([ee_orientation, target_orientation])
            slerp = Slerp([0, 1], r)
            orientation_traj = slerp(np.linspace(0, 1, n_splits)).as_quat()
        else:
            orientation_traj = [ee_orientation] * n_splits

        # Follow the generated trajectory.
        self._follow_ee_trajectory(position_traj, orientation_traj)

    def _follow_ee_trajectory(self, position_traj, orientation_traj):
        """Executes a pre-computed trajectory of poses."""
        for pos, orient in zip(position_traj, orientation_traj):
            self._set_ee_pose(pos, orientation_quat=orient, max_iters=100, threshold=0.01)
            self._record_current_state()

    def _wait_for_stable_state(self, iters=1000):
        """
        Waits until the robot reaches a stable state.
        This is useful after setting joint positions or end-effector poses.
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
        
        # The base is at z=0. The xarm will be attached on top of it.
        self.create_base(scene, [0, 0, 0.45]) # Base is centered at z=0.45, so its top is at z=0.9

        # Create the table.
        self.create_object(scene, "box", [0.8, 0, 0.8], [1, 0, 0, 0], [0.6, 0.6, 0.02],
                    [0.7, 0.7, 0.7, 1.0], name="table", static=True, solref=[0.01, 1], solimp=[0.99, 0.999, 0.1])
    
        # Create the specified object.
        self.create_object(scene, obj_type=obj_type, pos=pos, quat=quat,
                    size=size, rgba=rgba, name=name, static=static)

        scene.find("site", "attachment_site").attach(self.create_xarm7())

        return scene

    def create_tabletop_scene_for_xarm(self):
        """Creates a tabletop scene and attaches the xArm7 robot to it."""
        scene = self.create_empty_scene()
        self.add_camera_to_scene(scene, "top_down_view", [0.7, 0., 2.5], [0.7, 0, 0])
        self.add_camera_to_scene(scene, "front_view", [2.0, 0., 1.5], [0, 0, 1])
        
        # The base is at z=0. The xarm will be attached on top of it.
        self.create_base(scene, [0, 0, 0.45]) # Base is centered at z=0.45, so its top is at z=0.9

        self.create_object(scene, "box", [0.8, 0, 0.8], [1, 0, 0, 0], [0.6, 0.6, 0.02],
                    [0.7, 0.7, 0.7, 1.0], name="table", static=True)
        

        #self.create_object(scene, obj_type="box", pos=[0.5, 0.1, 0.82],
        #    quat=[1, 0, 0, 0], size=[0.02, 0.02, 0.02], rgba=[1, 0, 0, 1], name="red_cube")

        #self.create_object(scene, obj_type="box", pos=[0.5, -0.1, 0.82], 
        #    quat=[1, 0, 0, 0], size=[0.02, 0.02, 0.02], rgba=[0, 1, 0, 1], name="green_cube")

        scene.find("site", "attachment_site").attach(self.create_xarm7())

        return scene

    def create_empty_scene(self):
        root = mjcf.RootElement()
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
        # This body is static by default because it has no joint.
        # FIX: Removed invalid 'static=True' argument from the geom.
        body.add("geom", type="box", size=[0.1, 0.1, position[2]], rgba=rgba, name="base_geom")
        # Attachment site is on top of the base.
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
    
    def get_object_position(sefl, data, name):
        """
        Returns the position of an object in the scene.
        """
        return data.body(name).xpos
    
    def create_composite_cone(self, root, base_pos, height, base_radius,
                          num_slices, rgba, name=None, density=1000, friction=None):
        """
        Creates a cone-like object by stacking multiple cylinder primitives.
        This is excellent for physically stable manipulation.
        """
        # Create the main body for the cone, which will have the free joint
        cone_body = root.worldbody.add('body', name=name, pos=base_pos)
        cone_body.add('joint', type='free')

        slice_height = height / num_slices
        
        for i in range(num_slices):
            # Calculate radius and position for this slice
            # Radius shrinks linearly from base_radius to nearly zero
            slice_radius = base_radius * (num_slices - i) / num_slices
            # Position of the center of this slice
            slice_pos_z = (i * slice_height) + (slice_height / 2.0)

            # Add a cylinder geom for this slice, relative to the cone_body
            cone_body.add('geom',
                        type='cylinder',
                        pos=[0, 0, slice_pos_z], # Position relative to the body
                        size=[slice_radius, slice_height / 2.0],
                        rgba=rgba,
                        density=density,
                        friction=friction)
        return root

    def create_composite_sq_pyramid(self, root, base_pos, height, base_width,
                                    num_slices, rgba, name=None, density=1000, friction=None):
        """
        Creates a square pyramid by stacking multiple box primitives.
        This provides an excellent physical approximation.
        """
        # Create the main body for the pyramid, which will have the free joint
        pyramid_body = root.worldbody.add('body', name=name, pos=base_pos)
        pyramid_body.add('joint', type='free')

        slice_height = height / num_slices
        
        for i in range(num_slices):
            # Width of the current slice shrinks linearly from base_width to nearly zero
            slice_width = base_width * (num_slices - i) / num_slices
            
            # Position of the center of this slice
            slice_pos_z = (i * slice_height) + (slice_height / 2.0)

            # Add a box geom for this slice, relative to the pyramid_body
            pyramid_body.add('geom',
                            type='box',
                            pos=[0, 0, slice_pos_z],
                            # size is half-dimensions
                            size=[slice_width / 2.0, slice_width / 2.0, slice_height / 2.0],
                            rgba=rgba,
                            density=density,
                            friction=friction)
        return pyramid_body


    # ... (The IK helper functions: qpos_from_site_pose and nullspace_method go here) ...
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
    # Initialize the environment
    env = BaseXArm7Env(render_mode="gui")

    # Add a cube to the scene
    # create_object(root, obj_type, pos, quat, size, rgba, name=None, static=False)

    # move cube1 on top of cube2

    target_pos_1 = [0.5, 0.1, 1.0]
    target_rot = [0, 180, 0]
    target_pos_2 = [0.5, -0.1, 1.0]

    env._set_ee_in_cartesian(target_pos_1, rotation_euler=target_rot)

    env._wait_for_stable_state()

    # Close gripper to pick up cube
    env.close_gripper()

    # Move cube1 to the target position
    env._set_ee_in_cartesian(target_pos_2, rotation_euler=target_rot)

    # Open gripper to place cube1 on top of cube2
    env.open_gripper()

    # loop
    while True:
        env._step()