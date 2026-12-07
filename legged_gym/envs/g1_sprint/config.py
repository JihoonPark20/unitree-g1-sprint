"""Paper-specified settings and explicit implementation choices (see README)."""

from legged_gym.envs.g1_sprint.robot_config import G1FlatCfg, G1FlatCfgPPO
from legged_gym.paths import DEFAULT_PRIOR


class SprintCfg(G1FlatCfg):
    class env(G1FlatCfg.env):
        num_envs = 4096
        history_length = 1  # LSTM owns temporal state.

    class reference:
        checkpoint = str(DEFAULT_PRIOR)
        blend_speed = 0.4

    class control(G1FlatCfg.control):
        decimation = 4  # 200 Hz physics, 50 Hz policy
        stiffness = {
            **G1FlatCfg.control.stiffness, ".*_hip_pitch_joint": 200.0,
            ".*_knee_joint": 300.0, ".*_(shoulder_pitch|elbow)_joint": 80.0,
            ".*_ankle_pitch_joint": 40.0,
        }
        damping = {
            **G1FlatCfg.control.damping, ".*_hip_pitch_joint": 4.0, ".*_knee_joint": 8.0,
            ".*_ankle_pitch_joint": 2.0, ".*_(shoulder_pitch|elbow)_joint": 2.0,
        }
        # MJCF actuator ctrlrange; the inherited 25 Nm default under-limited ankles and waist roll/pitch.
        effort_limits = {**G1FlatCfg.control.effort_limits, ".*_ankle_.*": 50.0, "waist_(roll|pitch)_joint": 50.0}
        # Unitree actuator model (docs/training.md), off by default. Values from unitree_rl_lab
        # assets/robots/unitree_actuators.py; "x2" is two N5020-16 in parallel.
        torque_speed_envelope = False
        actuator_friction = False
        actuator_armature = False  # Replace the uniform armature with each actuator's reflected inertia.
        actuator_models = {
            "N7520-14.3": {"y1": 71.0, "y2": 83.3, "x1": 22.63, "x2": 35.52, "fs": 1.6, "fd": 0.16, "armature": 0.01017752},
            "N7520-22.5": {"y1": 111.0, "y2": 131.0, "x1": 14.5, "x2": 22.7, "fs": 2.4, "fd": 0.24, "armature": 0.025101925},
            "N5020-16": {"y1": 24.8, "y2": 31.9, "x1": 30.86, "x2": 40.13, "fs": 0.6, "fd": 0.06, "armature": 0.003609725},
            "N5020-16x2": {"y1": 49.6, "y2": 63.8, "x1": 30.86, "x2": 40.13, "fs": 1.2, "fd": 0.12, "armature": 0.00721945},
            "W4010-25": {"y1": 4.8, "y2": 8.6, "x1": 15.3, "x2": 24.76, "fs": 0.6, "fd": 0.06, "armature": 0.00425},
        }
        joint_actuators = {
            ".*_hip_(pitch|yaw)_joint": "N7520-14.3", "waist_yaw_joint": "N7520-14.3",
            ".*_hip_roll_joint": "N7520-22.5", ".*_knee_joint": "N7520-22.5",
            ".*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow|wrist_roll)_joint": "N5020-16",
            ".*_ankle_(pitch|roll)_joint": "N5020-16x2", "waist_(roll|pitch)_joint": "N5020-16x2",
            ".*_wrist_(pitch|yaw)_joint": "W4010-25",
        }
        action_scale = 0.25
        clip_actions = 2.0
        # Physical residual bounds, in radians, around the prior/default pose.
        # Shoulder roll/yaw are outside the ten-joint motion prior.
        residual_limits = {".*": 0.5, ".*_shoulder_(roll|yaw)_joint": 0.15}
        max_latency_steps = 0  # Enable latency randomization after basic gait validation.

    class domain_rand(G1FlatCfg.domain_rand):
        push_robots = False  # Baseline gait learning; mass/friction/noise stay enabled.

    class termination(G1FlatCfg.termination):
        feet_crossing_margin = 0.02  # Left foot at least 2 cm right of right foot.
        feet_crossing_duration_s = 0.1  # Consecutive control steps; allow brief recovery.

    class commands(G1FlatCfg.commands):
        # SPRINT expands "from static standing"; forward speed only, lateral and yaw commands stay zero.
        ranges = [[0.0, 0.4], [0.0, 0.0], [0.0, 0.0]]
        limit_ranges = [[0.0, 6.0], [0.0, 0.0], [0.0, 0.0]]
        standing_fraction = 0.05
        acceleration_limit = 1.0
        curriculum_bin_width = 0.2  # m/s
        curriculum_threshold = 0.8  # Forward tracking score over the gait cycles of a segment.
        curriculum_increment = 0.2
        curriculum_neighbor_range = 0.2  # m/s; bins within this distance of a success gain weight.
        curriculum_min_settled_s = 2.0
        curriculum_settle_tolerance = 0.02  # Filtered vx must reach the sampled command.
        # Anti-standing guard on top of the score threshold.
        curriculum_min_command = 0.2  # m/s
        curriculum_min_speed_ratio = 0.5  # Mean forward speed / command.

    class rewards(G1FlatCfg.rewards):
        soft_dof_pos_limit = 1.0
        # Unpublished kernel widths are tuned for actual motion tracking.
        # These are not the authors' settings.
        tracking_sigma = 0.1
        tracking_ang_sigma = 0.25
        # Same ten-joint sum / maximum 3, with a narrower tracking tolerance
        # to distinguish following the prior from cancelling it to stand still.
        prior_sigma = 0.03
        min_feet_distance = 0.12  # Signed separation: reversed left/right ordering is also penalized.
        swing_duty = 0.4
        scales = {
            "tracking_lin_vel": 2.0,
            "tracking_ang_vel": 1.0,
            "prior": 0.3,
            "close_feet": -100.0,
            "air_height": 5.0,
            "low_speed_air": -6.0,
            "high_speed_ground": -3.0,
            "feet_parallel": 1.0,
            "feet_slide": -10.0,
            # No RuN equivalent: unit penalty budget (RuN alive scale = 1),
            # normalized by max two-foot deficit 2*0.4/0.6. A heuristic.
            "swing_deficit": -0.75,
            "alive": 1.0,
            "torques": -5e-6,
            "dof_acc": -2e-8,
            "dof_pos_limits": -10.0,
            "dof_vel": -5e-4,
            "ang_vel_xy": -0.5,
            "base_height": -30.0,
            # RuN's -2 projected-gravity penalty scale, with SPRINT Eq.14
            # speed-dependent dead zone retained. Not an identical reward.
            "torso_pitch": -2.0,
        }


class SprintPPOCfg(G1FlatCfgPPO):
    class viewer:
        enabled = True
        history_points = 500
        host = "127.0.0.1"
        max_fps = 15
        port = 8080

    class runner(G1FlatCfgPPO.runner):
        experiment_name = "g1_sprint"
        num_steps_per_env = 96  # 1.92 s BPTT window: covers the slowest (0.6 Hz) stride.
        log_interval = 1  # Console only; TensorBoard and Viser update every iteration.

    class policy(G1FlatCfgPPO.policy):
        recurrent = True
        actor_hidden_dims = []
        critic_hidden_dims = [256, 128]  # SPRINT specifies the actor only.
        obs_normalization = True
        activation = "elu"
        init_noise_std = 0.3
        noise_std_range = [0.1, 0.5]  # Applied to the actual rsl-rl distribution.

    class algorithm(G1FlatCfgPPO.algorithm):
        learning_rate = 3e-4
        entropy_coef = 0.001


SPRINT_TASKS = {
    "g1_sprint": (SprintCfg, SprintPPOCfg),
}
