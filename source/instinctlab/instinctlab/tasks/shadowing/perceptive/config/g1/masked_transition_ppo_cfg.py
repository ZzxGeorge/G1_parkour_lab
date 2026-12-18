"""Two groups: the existing OmniLoco task and a spatially masked climb transition."""

from copy import deepcopy
import numpy as np
import torch
import isaaclab.envs.mdp as mdp
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg
from isaaclab.utils import configclass

from instinctlab.envs import InstinctRlEnv
from instinctlab.tasks.locomotion.config.g1.omni_loco_env_cfg import (
    G1OmniLocoEnvCfg, G1OmniLocoSceneCfg, LocoTeacherPolicyObsCfg,
    OMNI_LOCO_OBSERVATION_TERMS, OMNI_LOCO_OBSERVATION_DIMS,
)
from . import perceptive_parkour_cfg as climb
from . import masked_transition_utils as task
from .masked_transition_motion import TransitionMotion
from .unified_ppo_utils import velocity_arrow_data, env_marker_positions


TRACKED_BODIES = ("pelvis", "torso_link", "left_knee_link", "right_knee_link",
                  "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


class MaskedVelocityCommand(UniformVelocityCommand):
    @property
    def command(self):
        return task.effective_command(self._env, self.vel_command_b)

    def _update_metrics(self):
        # Keep the native locomotion metrics, but compare against the effective transition command.
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        command = self.command
        self.metrics["error_vel_xy"] += torch.norm(command[:, :2] - self.robot.data.root_lin_vel_b[:, :2], dim=-1) / steps
        self.metrics["error_vel_yaw"] += torch.abs(command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]) / steps


class MaskedTerm(ManagerTermBase):
    """Resolve a native reward/termination unchanged, then gate its output by reward mask."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.params = deepcopy(cfg.params["term_params"])
        for value in self.params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)
        self.func = cfg.params["term_func"]
        if isinstance(self.func, type) and issubclass(self.func, ManagerTermBase):
            inner = deepcopy(cfg)
            inner.params = self.params
            self.func = self.func(inner, env)

    def __call__(self, env, mask: str, term_func, term_params: dict):
        active = task.loco_mask(env) if mask == "loco" else task.climb_mask(env)
        value = self.func(env, **self.params)
        return torch.where(active, value, torch.zeros_like(value))

    def reset(self, env_ids=None):
        if isinstance(self.func, ManagerTermBase):
            self.func.reset(env_ids=env_ids)


def masked(term, mask):
    kwargs = {"weight": term.weight} if isinstance(term, RewardTermCfg) else {"time_out": term.time_out}
    return type(term)(func=MaskedTerm, params={"mask": mask, "term_func": term.func,
                                             "term_params": deepcopy(term.params)}, **kwargs)


class LocoReset(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.params = deepcopy(cfg.params["event_params"])
        for value in self.params.values():
            if isinstance(value, SceneEntityCfg):
                value.resolve(env.scene)

    def __call__(self, env, env_ids, event_func, event_params: dict):
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        ids = ids[task.group_ids(env)[ids] == 0]
        if ids.numel():
            event_func(env, ids, **self.params)


@configclass
class MaskedSceneCfg(G1OmniLocoSceneCfg):
    vault_box = climb._box_cfg(climb.CLIMB_BOXES, debug_vis=False)


@configclass
class MaskedHist5PolicyObsCfg(LocoTeacherPolicyObsCfg):
    def __post_init__(self):
        super().__post_init__()
        for name in OMNI_LOCO_OBSERVATION_TERMS:
            getattr(self, name).history_length = 5
            getattr(self, name).flatten_history_dim = True


@configclass
class MaskedMonitorsCfg:
    pass


@configclass
class G1MaskedTransitionPpoEnvCfg(G1OmniLocoEnvCfg):
    scene: MaskedSceneCfg = MaskedSceneCfg(num_envs=1024, env_spacing=16.)
    monitors: MaskedMonitorsCfg = MaskedMonitorsCfg()
    loco_env_fraction = 0.50  # Remaining environments are Transition.
    motion_npz_path = str(climb.CLIMB_DIR / climb.CLIMB_FILE)
    motion_start_fraction = 0.12
    mask_entry_s_m: float | None = None
    mask_exit_s_m: float | None = None
    goal_extra_distance_m = 2.0
    goal_radius_m = 0.3
    reset_stage_weights = (0.40, 0.40, 0.20, 0.0)  # approach / climb / exit / goal approach
    climb_reset_fraction_range = (0.12, 0.90)
    front_extra_distance_range_m = (0.5, 1.5)  # Additional distance before the NPZ 12% boundary.
    exit_extra_distance_range_m = (0.05, 0.65)  # Beyond the NPZ final-position boundary.
    goal_reset_distance_range_m = (0.45, 0.9)  # Before the far goal; outside the arrival radius.
    reset_lateral_jitter_m = 0.04
    box_xy_jitter_m = 0.1
    box_yaw_jitter_rad = 0.05
    reset_randomization = True
    reset_front_only = False
    corridor_margin_m = 0.03
    max_climb_time_s = 10.
    show_play_markers = False
    stage3_velocity_arrow_height = 1.15
    stage3_velocity_arrow_separation = 0.18
    stage3_velocity_arrow_scale = 0.7

    def __post_init__(self):
        super().__post_init__()
        # Override the parent's camera mode so the viewport allows free movement.
        self.viewer.origin_type = "env"
        self.scene.height_scanner.mesh_prim_paths = ["/World/ground", MultiMeshRayCasterCfg.RaycastTargetCfg(
            prim_expr="/World/envs/env_.*/VaultBox", track_mesh_transforms=True)]
        self.commands.base_velocity.class_type = MaskedVelocityCommand
        self.commands.base_velocity.debug_vis = False  # Custom arrows use the effective command.
        self.commands.base_velocity.rel_standing_envs = 0.30  # Effective only for the Loco group.
        self.observations.policy = LocoTeacherPolicyObsCfg()
        self.observations.critic = deepcopy(self.observations.policy)
        self.observations.critic.enable_corruption = False
        self.observations.critic.base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
        self.observations.critic.group = ObservationTermCfg(func=task.group_observation)
        self.observations.critic.masks = ObservationTermCfg(func=task.mask_observation)
        self.observations.critic.goal = ObservationTermCfg(func=task.goal_delta)
        self.observations.critic.reference = ObservationTermCfg(func=task.reference_observation)
        # Preserve OmniLoco's rewards, with a stronger stand-still penalty for this PPO task.
        terms = {}
        for name, original in vars(self.rewards).items():
            if isinstance(original, RewardTermCfg):
                term = deepcopy(original)
                if name == "termination_penalty":
                    term.func = task.failure_signal  # Reaching the task goal is success, not a locomotion failure.
                terms["loco_" + name] = masked(term, "loco")
        terms["loco_stand_still"].weight = -1.0
        for kind, weight, std in (("root_pos", 1., 0.3), ("root_quat", 1., 0.4),
                                  ("joint_pos", 1., 0.3), ("body_pos", 1., 0.3),
                                  ("body_quat", 0.5, 0.4), ("root_vel", 0.5, 1.)):
            terms["climb_" + kind] = masked(RewardTermCfg(func=task.climb_tracking, weight=weight,
                                                        params={"kind": kind, "std": std}), "climb")
        for name in ("action_rate_l2", "dof_pos_limits"):
            terms["climb_" + name] = masked(deepcopy(getattr(self.rewards, name)), "climb")
        terms["transition_proximity"] = RewardTermCfg(func=task.task_proximity, weight=0.5)
        terms["transition_goal"] = RewardTermCfg(func=task.goal_reward, weight=10.)
        terms["transition_failure"] = RewardTermCfg(func=task.transition_failure_penalty, weight=-5.)
        self.rewards = terms
        self.terminations.base_contact = masked(self.terminations.base_contact, "loco")
        self.terminations.transition_fallen = TerminationTermCfg(func=task.transition_fallen)
        self.terminations.transition_corridor = TerminationTermCfg(func=task.transition_outside_corridor)
        self.terminations.climb_stalled = TerminationTermCfg(func=task.climb_stalled)
        self.terminations.goal = TerminationTermCfg(func=task.success, time_out=False)
        for name in ("reset_base", "reset_robot_joints"):
            term = getattr(self.events, name)
            setattr(self.events, name, EventTermCfg(func=LocoReset, mode="reset",
                params={"event_func": term.func, "event_params": deepcopy(term.params)}))
        self.events.reset_transition = EventTermCfg(func=task.reset_transition, mode="reset")
        self.run_name = "MaskedTransition_Start12_End100"


@configclass
class G1MaskedTransitionPpoHist5EnvCfg(G1MaskedTransitionPpoEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = MaskedHist5PolicyObsCfg()
        self.run_name += "_Hist5"


@configclass
class G1MaskedTransitionPpoEnvCfg_PLAY(G1MaskedTransitionPpoEnvCfg):
    show_play_markers = True
    reset_randomization = False
    reset_front_only = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


@configclass
class G1MaskedTransitionPpoHist5EnvCfg_PLAY(G1MaskedTransitionPpoEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = MaskedHist5PolicyObsCfg()
        self.observations.policy.enable_corruption = False


class G1MaskedTransitionPpoEnv(InstinctRlEnv):
    student_history_frames = 1

    def load_managers(self):
        loco_count = task.loco_env_count(self)
        self._motion = TransitionMotion(self.cfg.motion_npz_path, self.cfg.scene.robot.spawn.asset_path,
                                        self.cfg.motion_start_fraction)
        # Resolve after Hydra overrides so changing the NPZ path also recomputes automatic boundaries.
        if self.cfg.mask_entry_s_m is None:
            self.cfg.mask_entry_s_m = self._motion.entry_s
        if self.cfg.mask_exit_s_m is None:
            self.cfg.mask_exit_s_m = self._motion.exit_s
        if not self.cfg.mask_entry_s_m < self.cfg.mask_exit_s_m:
            raise ValueError("mask_entry_s_m must be smaller than mask_exit_s_m.")
        if (not np.isfinite([self.cfg.mask_entry_s_m, self.cfg.mask_exit_s_m,
                             self.cfg.goal_extra_distance_m, self.cfg.goal_radius_m]).all()
                or self.cfg.goal_radius_m <= 0
                or self._motion.exit_s + self.cfg.goal_extra_distance_m - self.cfg.goal_radius_m <= self.cfg.mask_exit_s_m):
            raise ValueError("The finite goal region must lie beyond the climb exit boundary.")
        for name in ("front_extra_distance_range_m", "exit_extra_distance_range_m", "goal_reset_distance_range_m"):
            bounds = getattr(self.cfg, name)
            if len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError(f"Invalid {name}: require two finite distances with 0 <= min <= max.")
        if (self.cfg.exit_extra_distance_range_m[1] >= self.cfg.goal_extra_distance_m - self.cfg.goal_radius_m
                or self.cfg.goal_reset_distance_range_m[0] <= self.cfg.goal_radius_m
                or self.cfg.goal_reset_distance_range_m[1] >= self.cfg.goal_extra_distance_m):
            raise ValueError("Exit/goal reset stages must start between the exit boundary and the goal region.")
        weights = np.asarray(self.cfg.reset_stage_weights)
        if weights.shape != (4,) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("reset_stage_weights needs four non-negative finite weights with positive sum.")
        if not self.cfg.motion_start_fraction <= self.cfg.climb_reset_fraction_range[0] <= self.cfg.climb_reset_fraction_range[1] < 1:
            raise ValueError("Climb reset fractions must stay within [motion_start_fraction, 1).")
        robot = self.scene["robot"]
        joint_ids = [self._motion.joint_names.index(name) for name in robot.joint_names]
        self._tracked_body_ids, names = robot.find_bodies(list(TRACKED_BODIES), preserve_order=True)
        if tuple(names) != TRACKED_BODIES:
            raise RuntimeError(f"Tracked robot body mismatch: {names}")
        values = {"root_pos": self._motion.root_pos, "root_quat": self._motion.root_quat,
                  "root_vel": self._motion.root_vel, "root_ang_vel": self._motion.root_ang_vel,
                  "joint_pos": self._motion.joint_pos[:, joint_ids], "joint_vel": self._motion.joint_vel[:, joint_ids],
                  "body_pos": np.stack([self._motion.body_pos[name] for name in names], axis=1),
                  "body_quat": np.stack([self._motion.body_quat[name] for name in names], axis=1)}
        values["body_vel"] = np.gradient(values["body_pos"], 1 / self._motion.fps, axis=0)
        self._motion_tensors = {name: torch.as_tensor(value, dtype=torch.float32, device=self.device) for name, value in values.items()}
        self._phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._reset_stage = torch.full_like(self._phase, -1)
        self._climb_entry_step = torch.zeros_like(self._phase)
        self._reference_seed_time = torch.full((self.num_envs,), self._motion.start_time, device=self.device)
        self._task_state_stamp = self._reference_cache_stamp = -1
        self._reference_cache = None
        self._foot_ids, _ = self.scene["contact_forces"].find_bodies(".*_ankle_roll_link")
        if len(self._foot_ids) != 2:
            raise RuntimeError("Masked transition PPO requires two ankle-roll contact bodies.")
        contact_params = self.cfg.terminations.base_contact.params["term_params"]
        self._goal_illegal_body_ids, _ = self.scene["contact_forces"].find_bodies(contact_params["sensor_cfg"].body_names)
        super().load_managers()
        self._validate_policy_contract()
        print(f"[Masked PPO] Loco={loco_count}/{self.num_envs} ({loco_count / self.num_envs:.1%}), "
              f"Transition={self.num_envs - loco_count}/{self.num_envs} ({1 - loco_count / self.num_envs:.1%}); "
              f"entry={self.cfg.mask_entry_s_m:.4f} m, "
              f"exit={self.cfg.mask_exit_s_m:.4f} m from front face; goal=NPZ end + {self.cfg.goal_extra_distance_m:g} m.")
        self._type_markers = self._velocity_arrows = None
        if self.cfg.show_play_markers:
            self._type_markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/MaskedTransitionTypes", markers={
                    "loco": sim_utils.SphereCfg(radius=0.14, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.))),
                    "transition_loco_mask": sim_utils.ConeCfg(radius=0.16, height=0.3,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2))),
                    "transition_climb_mask": sim_utils.CuboidCfg(size=(0.24, 0.24, 0.24),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1., 0.5, 0.05))),
                }))
            green, blue = deepcopy(GREEN_ARROW_X_MARKER_CFG.markers["arrow"]), deepcopy(BLUE_ARROW_X_MARKER_CFG.markers["arrow"])
            green.scale = blue.scale = (1., 1., 1.)
            self._velocity_arrows = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/MaskedTransitionVelocity", markers={"command": green, "actual": blue}))
            print("[Masked Play] Blue sphere=Loco; green cone=Transition loco mask; orange cube=Transition climb mask.")

    def _validate_policy_contract(self):
        dims = tuple(int(torch.tensor(shape).prod()) for shape in self.observation_manager.group_obs_term_dim["policy"])
        if (tuple(self.observation_manager.active_terms["policy"]) != OMNI_LOCO_OBSERVATION_TERMS
                or dims != tuple(d * self.student_history_frames for d in OMNI_LOCO_OBSERVATION_DIMS)
                or self.action_manager.total_action_dim != 29):
            raise RuntimeError(f"Masked transition actor contract mismatch: {dims}")

    def _update_play_markers(self):
        if getattr(self, "_type_markers", None) is not None:
            indices = torch.where(task.group_ids(self) == 0, 0, torch.where(task.climb_mask(self), 2, 1))
            self._type_markers.visualize(translations=env_marker_positions(self), marker_indices=indices)
            self._velocity_arrows.visualize(**velocity_arrow_data(self, command=self.command_manager.get_command("base_velocity")))

    def step(self, action):
        result = super().step(action)
        self._update_play_markers()
        transition = task.group_ids(self).bool()
        self.extras.setdefault("step", {}).update({
            "Masked/loco_mask_fraction": task.loco_mask(self).float().mean(),
            "Masked/transition_climb_fraction": task.climb_mask(self)[transition].float().mean(),
        })
        return result

    def _reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        group = task.group_ids(self)[ids]
        valid = self.episode_length_buf[ids] > 0
        logs = {}
        for value, name in ((0, "loco"), (1, "transition")):
            selected = ids[(group == value) & valid]
            logs[f"Masked/{name}_failure_rate"] = task.failure_signal(self)[selected]
        for stage, name in ((0, "front"), (1, "climb_seed"), (2, "exit_seed"), (3, "goal_seed")):
            selected = ids[(group == 1) & valid & (self._reset_stage[ids] == stage)]
            logs[f"Masked/{name}_goal_rate"] = task.success(self)[selected].float()
        super()._reset_idx(env_ids)
        self.extras.setdefault("log", {}).update(logs)
        self._update_play_markers()


class G1MaskedTransitionPpoHist5Env(G1MaskedTransitionPpoEnv):
    student_history_frames = 5
