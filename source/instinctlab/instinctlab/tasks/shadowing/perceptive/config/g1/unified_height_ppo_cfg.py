"""Stage III: locomotion/Climb58 anchors and reference-free transition PPO, without AMP."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.managers import (
    EventTermCfg, ManagerTermBase, ObservationGroupCfg, ObservationTermCfg,
    RewardTermCfg, SceneEntityCfg, TerminationTermCfg,
)
from isaaclab.utils import configclass

import instinctlab.envs.mdp as instinct_mdp
from instinctlab.envs import InstinctRlEnv
from instinctlab.tasks.locomotion.config.g1.flat_env_cfg import G1FlatRewardsCfg
from . import perceptive_parkour_cfg as climb
from . import unified_height_dagger_cfg as stage2

from .unified_ppo_utils import (
    LOCO, SKILL, TRANSITION, group_ids, group_one_hot, velocity_command, box_frame,
    goal_delta, reference_state, goal_status, track_velocity, proximity, goal_bonus, recovered, fallen, outside_corridor,
    validate_reset_distances, standing_face_distances, env_marker_positions, velocity_arrow_data,
)

MOTION_START_FRACTION = 0.12
with np.load(climb.CLIMB_DIR / climb.CLIMB_FILE) as _motion:
    _clip_start = _motion["base_pos_w"][int(len(_motion["base_pos_w"]) * MOTION_START_FRACTION), :2]
_box_pos, _box_quat, _box_size = climb.CLIMB_BOXES[climb.CLIMB_FILE]
# Box-local Y is the narrow traversal axis; sign is taken from the demonstration.
_normal = np.array([-2 * _box_quat[0] * _box_quat[3], 1 - 2 * _box_quat[3] ** 2])
APPROACH_SIGN = float(np.sign(np.dot(np.array(_box_pos[:2]) - _clip_start, _normal)))


class RoutedTerm(ManagerTermBase):
    """Route an existing MDP term, resolving its nested entity parameters once."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.params = deepcopy(cfg.params["reward_params"])
        for value in self.params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        self.func = cfg.params["reward_func"]
        if isinstance(self.func, type) and issubclass(self.func, ManagerTermBase):
            inner_cfg = deepcopy(cfg)
            inner_cfg.params = self.params
            self.func = self.func(inner_cfg, env)

    def __call__(self, env, group: int, reward_func, reward_params: dict):
        result = self.func(env, **self.params)
        return torch.where(group_ids(env) == group, result, torch.zeros_like(result))

    def reset(self, env_ids=None):
        if isinstance(self.func, ManagerTermBase):
            self.func.reset(env_ids)


def routed(term, group):
    return type(term)(func=RoutedTerm, **({"weight": term.weight} if hasattr(term, "weight")
                                       else {"time_out": term.time_out}),
                      params={"group": group, "reward_func": term.func, "reward_params": deepcopy(term.params)})


def reset_ppo_scene(env, env_ids: torch.Tensor, reference_reset_params: dict,
                    randomize: bool = True, front_only: bool = False):
    """Place boxes and reset front/reference-seeded/exit episodes in one ordered event."""
    groups = group_ids(env)
    loco = env_ids[groups[env_ids] == LOCO]
    skill = env_ids[groups[env_ids] == SKILL]
    trans = env_ids[groups[env_ids] == TRANSITION]
    env._stage3_goal_reached[env_ids] = False
    env._stage3_goal_step[env_ids] = 0
    env._stage3_reset_region[env_ids] = -1
    # Fixed skill box stays aligned to the reference. Only transition geometry is perturbed.
    box = env.scene["vault_box"]
    pose = box.data.default_root_state[env_ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[env_ids]
    flat_mask = groups[env_ids] == LOCO
    pose[flat_mask, 2] -= 100.0
    if randomize and trans.numel():
        mask = groups[env_ids] == TRANSITION
        pose[mask, :2] += torch.empty((len(trans), 2), device=env.device).uniform_(-0.1, 0.1)
        yaw = torch.empty(len(trans), device=env.device).uniform_(-0.05, 0.05)
        zero = torch.zeros_like(yaw)
        pose[mask, 3:7] = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zero, zero, yaw), pose[mask, 3:7])
    box.write_root_pose_to_sim(pose, env_ids=env_ids)
    box.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)
    if loco.numel():
        mdp.reset_root_state_uniform(env, loco, pose_range={"yaw": (-3.14, 3.14)} if randomize else {},
                                     velocity_range={})
        mdp.reset_joints_by_scale(env, loco, position_range=(0.9, 1.1) if randomize else (1., 1.),
                                 velocity_range=(0., 0.))
    if skill.numel():
        instinct_mdp.reset_robot_state_by_reference(env, skill, **reference_reset_params)
    if not trans.numel():
        return
    robot = env.scene["robot"]
    # 50% approach, 25% valid demonstration states, 25% far-side exploration seeds.
    samples = torch.zeros(len(trans), device=env.device) if front_only else torch.rand(len(trans), device=env.device)
    env._stage3_reset_region[trans] = torch.where(samples < 0.5, 0, torch.where(samples < 0.75, 1, 2))
    mid = trans[(samples >= 0.5) & (samples < 0.75)]
    if mid.numel():
        params = deepcopy(reference_reset_params)
        params["randomize_pose_range"] = {}
        params["randomize_joint_pos_range"] = (0., 0.)
        instinct_mdp.reset_robot_state_by_reference(env, mid, **params)
        # Transform the seed with the randomized box so contacts remain aligned.
        old_center = robot.data.root_pos_w.new_tensor(_box_pos).expand(len(mid), -1) + env.scene.env_origins[mid]
        old_quat = robot.data.root_quat_w.new_tensor(_box_quat).expand(len(mid), -1)
        delta_quat = math_utils.quat_mul(box.data.root_quat_w[mid], math_utils.quat_conjugate(old_quat))
        root = robot.data.root_state_w[mid, :7].clone()
        root[:, :3] = box.data.root_pos_w[mid] + math_utils.quat_apply(delta_quat, root[:, :3] - old_center)
        root[:, 3:7] = math_utils.quat_mul(delta_quat, root[:, 3:7])
        velocity = robot.data.root_state_w[mid, 7:13].clone()
        velocity[:, :3] = math_utils.quat_apply(delta_quat, velocity[:, :3])
        velocity[:, 3:] = math_utils.quat_apply(delta_quat, velocity[:, 3:])
        robot.write_root_pose_to_sim(root, env_ids=mid)
        robot.write_root_velocity_to_sim(velocity, env_ids=mid)
    standing_mask = (samples < 0.5) | (samples >= 0.75)
    standing = trans[standing_mask]
    if standing.numel():
        center, normal, lateral = box_frame(env)
        front_mask = samples[standing_mask] < 0.5
        distance = standing_face_distances(env, front_mask, randomize)
        distance = (_box_size[1] / 2 + distance) * torch.where(front_mask, -1., 1.)
        root = robot.data.default_root_state[standing, :7].clone()
        root[:, :3] += env.scene.env_origins[standing]
        root[:, :2] = (center[standing] + normal[standing] * distance.unsqueeze(-1))[:, :2]
        if randomize:
            root[:, :2] += lateral[standing, :2] * torch.empty(len(standing), 1, device=env.device).uniform_(-0.08, 0.08)
        yaw = torch.atan2(normal[standing, 1], normal[standing, 0])
        zero = torch.zeros_like(yaw)
        root[:, 3:7] = math_utils.quat_from_euler_xyz(zero, zero, yaw)
        robot.write_root_pose_to_sim(root, env_ids=standing)
        robot.write_root_velocity_to_sim(torch.zeros((len(standing), 6), device=env.device), env_ids=standing)
        joints = robot.data.default_joint_pos[standing]
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=standing)


@configclass
class PpoPolicyObsCfg(stage2.Stage2PolicyObsCfg):
    velocity_command = ObservationTermCfg(func=velocity_command)


@configclass
class PpoHist5PolicyObsCfg(stage2.Stage2Hist5PolicyObsCfg):
    velocity_command = ObservationTermCfg(func=velocity_command)


@configclass
class PpoExtraCriticObsCfg(ObservationGroupCfg):
    group = ObservationTermCfg(func=group_one_hot)
    goal = ObservationTermCfg(func=goal_delta)
    reference = ObservationTermCfg(func=reference_state)
    goal_status = ObservationTermCfg(func=goal_status)


@configclass
class G1UnifiedHeightPpoEnvCfg(stage2.G1UnifiedHeightDaggerEnvCfg):
    stage3_box_size = _box_size
    stage3_approach_sign = APPROACH_SIGN
    # Pelvis clearance from the near/far box face, not from its center (meters).
    stage3_front_distance_range = (1.5, 2.5)
    stage3_exit_distance_range = (0.5, 1.5)
    # Used when reset_ppo_scene(randomize=False), including Play.
    stage3_play_front_distance = 2.0
    stage3_play_exit_distance = 1.0
    stage3_show_env_markers = False
    stage3_show_velocity_arrows = False
    stage3_velocity_arrow_height = 1.15  # Above pelvis, in meters.
    stage3_velocity_arrow_separation = 0.18  # Actual arrow sits above command arrow.
    stage3_velocity_arrow_scale = 0.7  # Same length-to-speed scale for both arrows.

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.env_spacing = 16.0
        self.episode_length_s = 15.0
        self.observations.policy = PpoPolicyObsCfg()
        # The parent config needs its teacher critic during setup; replace it afterward.
        self.observations.critic = deepcopy(self.observations.policy)
        self.observations.critic.enable_corruption = False
        self.observations.critic.base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
        for name, term in vars(PpoExtraCriticObsCfg()).items():
            if isinstance(term, ObservationTermCfg):
                setattr(self.observations.critic, name, term)
        for name in ("teacher_loco", "teacher_vault", "teacher_route", "teacher_valid_mask", "teacher_loss_weight"):
            setattr(self.observations, name, None)
        motion = self.scene.motion_reference.motion_buffers[climb.vault_motion.MOTION_NAME]
        motion.motion_start_from_middle_range = (MOTION_START_FRACTION, 0.82)
        motion.motion_start_from_middle_weighted_ranges = list(stage2.CLIMB58_START_FRACTION_MIXTURE)
        self.scene.motion_reference.symmetric_augmentation_joint_mapping = None
        reset_params = deepcopy(self.events.reset_robot.params["vault_reset_params"])
        self.events.reset_robot = EventTermCfg(func=reset_ppo_scene, mode="reset",
            params={"reference_reset_params": reset_params, "randomize": True, "front_only": False})
        self.events.reset_vault_box = None
        self.terminations.illegal_reset_contact = None
        for name in ("base_pos_too_far", "base_pg_too_far", "link_pos_too_far", "dataset_exhausted"):
            term = getattr(self.terminations, name)
            originals = {"base_pos_too_far": instinct_mdp.pos_far_from_ref,
                         "base_pg_too_far": instinct_mdp.projected_gravity_far_from_ref,
                         "link_pos_too_far": instinct_mdp.link_pos_far_from_ref,
                         "dataset_exhausted": instinct_mdp.dataset_exhausted}
            term.func = originals[name]
            setattr(self.terminations, name, routed(term, SKILL))
        self.terminations.fallen = TerminationTermCfg(func=fallen)
        self.terminations.corridor = TerminationTermCfg(func=outside_corridor)
        self.terminations.recovered = TerminationTermCfg(func=recovered, time_out=True)
        terms = {}
        for name, term in vars(G1FlatRewardsCfg()).items():
            if isinstance(term, RewardTermCfg) and name not in ("action_rate_l2", "dof_pos_limits"):
                terms["loco_" + name] = routed(term, LOCO)
        for name, term in vars(self.rewards.rewards).items():
            if isinstance(term, RewardTermCfg) and "imitation" in name:
                terms["skill_" + name] = routed(term, SKILL)
        terms["skill_joint_pos"] = routed(RewardTermCfg(func=instinct_mdp.joint_pos_imitation_gauss,
            weight=1., params={"std": 0.3, "combine_method": "mean_prod"}), SKILL)
        for group, prefix in ((SKILL, "skill"), (TRANSITION, "transition")):
            terms[prefix + "_proximity"] = routed(RewardTermCfg(func=proximity, weight=1.), group)
        terms["skill_terminal_goal"] = routed(RewardTermCfg(func=proximity, weight=5.,
            params={"sigma": 0.5, "terminal": True}), SKILL)
        terms["transition_velocity"] = routed(RewardTermCfg(func=track_velocity, weight=2.), TRANSITION)
        terms["transition_yaw"] = routed(RewardTermCfg(func=track_velocity, weight=2.,
                                                    params={"angular": True}), TRANSITION)
        terms["transition_goal"] = RewardTermCfg(func=goal_bonus, weight=10.)
        terms["action_rate"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1)
        terms["joint_limits"] = RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.)
        terms["bad_contact"] = RewardTermCfg(func=mdp.undesired_contacts, weight=-2., params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["pelvis", "torso_link"]), "threshold": 1.})
        terms["failure"] = RewardTermCfg(func=mdp.is_terminated, weight=-5.)
        self.rewards.rewards = terms
        self.run_name = "UnifiedPPO_NoAMP_Clip02_Start12pct"


@configclass
class G1UnifiedHeightPpoHist5EnvCfg(G1UnifiedHeightPpoEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = PpoHist5PolicyObsCfg()
        self.run_name += "_Hist5"


@configclass
class G1UnifiedHeightPpoEnvCfg_PLAY(G1UnifiedHeightPpoEnvCfg):
    stage3_show_env_markers = True
    stage3_show_velocity_arrows = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
        self.events.reset_robot.params.update(randomize=False, front_only=True)
        motion = self.scene.motion_reference.motion_buffers[climb.vault_motion.MOTION_NAME]
        motion.motion_start_from_middle_weighted_ranges = None
        motion.motion_start_from_middle_range = (MOTION_START_FRACTION, MOTION_START_FRACTION)
        self.events.push_robot = None


@configclass
class G1UnifiedHeightPpoHist5EnvCfg_PLAY(G1UnifiedHeightPpoEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = PpoHist5PolicyObsCfg()
        self.observations.policy.enable_corruption = False


class G1UnifiedHeightPpoEnv(InstinctRlEnv):
    student_history_frames = 1

    def load_managers(self):
        if self.num_envs < 4 or self.num_envs % 4:
            raise ValueError("Unified PPO needs num_envs divisible by four, at least four (25/25/50 groups).")
        validate_reset_distances(self.cfg)
        self._stage3_goal_reached = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._stage3_goal_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._stage3_reset_region = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._stage3_foot_ids, _ = self.scene["contact_forces"].find_bodies(".*_ankle_roll_link")
        if len(self._stage3_foot_ids) != 2:
            raise RuntimeError("Unified PPO requires the two ankle-roll foot contact bodies.")
        super().load_managers()
        names = tuple(self.observation_manager.active_terms["policy"])
        dims = tuple(int(torch.tensor(dim).prod()) for dim in self.observation_manager.group_obs_term_dim["policy"])
        expected = tuple(d * self.student_history_frames for d in stage2.OMNI_LOCO_OBSERVATION_DIMS)
        if names != stage2.OMNI_LOCO_OBSERVATION_TERMS or dims != expected or self.action_manager.total_action_dim != 29:
            raise RuntimeError(f"Unified PPO actor contract mismatch: {names}, {dims}")
        print(f"[Stage III] 25% Loco / 25% Climb58 / 50% transition, obs={sum(dims)}, no AMP, start=12%.")
        self._stage3_env_markers = None
        if self.cfg.stage3_show_env_markers:
            self._stage3_env_markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/Stage3EnvironmentTypes",
                markers={
                    "loco_blue_sphere": sim_utils.SphereCfg(
                        radius=0.14,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)),
                        rigid_props=None, collision_props=None,
                    ),
                    "skill_orange_cube": sim_utils.CuboidCfg(
                        size=(0.24, 0.24, 0.24),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.05)),
                        rigid_props=None, collision_props=None,
                    ),
                    "transition_green_cone": sim_utils.ConeCfg(
                        radius=0.16, height=0.30,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2)),
                        rigid_props=None, collision_props=None,
                    ),
                },
            ))
            legend = {LOCO: "LOCO: blue sphere, sampled velocity command",
                      SKILL: "SKILL: orange cube, command [1, 0, 0]",
                      TRANSITION: "TRANSITION: green cone, command [1, 0, 0]"}
            for env_id, group in enumerate(group_ids(self).tolist()):
                print(f"[Stage III Play] env_{env_id} -> {legend[group]}")
            self._update_env_markers()
        self._stage3_velocity_arrows = None
        if self.cfg.stage3_show_velocity_arrows:
            command_arrow = deepcopy(GREEN_ARROW_X_MARKER_CFG.markers["arrow"])
            actual_arrow = deepcopy(BLUE_ARROW_X_MARKER_CFG.markers["arrow"])
            # Instance transforms supply all scaling; keep the prototypes at unit scale.
            command_arrow.scale = actual_arrow.scale = (1.0, 1.0, 1.0)
            self._stage3_velocity_arrows = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/Stage3VelocityArrows",
                markers={"command_green": command_arrow, "actual_blue": actual_arrow},
            ))
            print("[Stage III Play] Overhead velocity arrows: GREEN=command, BLUE=actual; length=speed.")
            self._update_velocity_arrows()

    def _update_env_markers(self):
        markers = getattr(self, "_stage3_env_markers", None)
        if markers is not None:
            markers.visualize(translations=env_marker_positions(self), marker_indices=group_ids(self))

    def _update_velocity_arrows(self):
        arrows = getattr(self, "_stage3_velocity_arrows", None)
        if arrows is not None:
            arrows.visualize(**velocity_arrow_data(self))

    def step(self, action):
        result = super().step(action)
        self._update_env_markers()
        self._update_velocity_arrows()
        return result

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        groups = group_ids(self)[ids]
        logs = {}
        for group, name in ((LOCO, "loco"), (SKILL, "skill"), (TRANSITION, "transition")):
            selected = ids[(groups == group) & (self.episode_length_buf[ids] > 0)]
            if hasattr(self, "termination_manager"):
                # Keep identical keys for asynchronous resets and distributed logging.
                # Empty tensors contribute no samples to the runner's mean.
                logs[f"Stage3/{name}_failure_rate"] = self.termination_manager.terminated[selected].float()
                if group == TRANSITION:
                    logs["Stage3/transition_goal_rate"] = self._stage3_goal_reached[selected].float()
                    logs["Stage3/transition_recovered_rate"] = recovered(self)[selected].float()
                    for region, label in ((0, "front"), (1, "seed"), (2, "exit")):
                        subset = selected[self._stage3_reset_region[selected] == region]
                        logs[f"Stage3/{label}_goal_rate"] = self._stage3_goal_reached[subset].float()
                        logs[f"Stage3/{label}_recovered_rate"] = recovered(self)[subset].float()
        super()._reset_idx(env_ids)
        self.extras.setdefault("log", {}).update(logs)
        self._update_env_markers()
        self._update_velocity_arrows()


class G1UnifiedHeightPpoHist5Env(G1UnifiedHeightPpoEnv):
    student_history_frames = 5
