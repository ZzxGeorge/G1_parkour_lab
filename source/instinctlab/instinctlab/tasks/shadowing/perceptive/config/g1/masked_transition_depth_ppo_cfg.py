"""Fine-tune the depth DAgger student on the masked-transition task."""

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg, SceneEntityCfg, ObservationGroupCfg, ObservationTermCfg

from .masked_transition_ppo_cfg import G1MaskedTransitionPpoEnvCfg, masked
from . import masked_transition_utils as task
from .unified_depth_dagger_cfg import G1UnifiedDepthDaggerEnv, configure_depth_policy
from .depth_distillation_utils import DEPTH_NEAR_M, DEPTH_FAR_M
from .d435i_camera import D435iDepthCfg


@configclass
class DepthPpoRandomizationCfg:
    """Hiking in the Wild, Appendix A.4.2, adapted to 48x32 optical Z.

    These strengths are training assumptions, not measured D435i statistics.
    Disabling this block restores the original pixel noise and timing pipeline.
    """
    enabled: bool = True
    far_noise_std_m: float = 0.030  # near sigma is depth_noise_std_m
    edge_threshold_m: float = 0.25
    edge_dropout_prob: float = 0.30
    patch_dropout_prob: float = 0.005  # per 2x3 region
    blur_prob: float = 0.50
    blur_sigma_px: float = 1.0  # 3x3 kernel
    ood_frame_prob: float = 0.002


@configclass
class ActionKeepObsCfg(ObservationGroupCfg):
    stages = ObservationTermCfg(func=task.action_keep_stage_weights)
    enable_corruption = False
    concatenate_terms = True


@configclass
class G1MaskedTransitionDepthPpoEnvCfg(G1MaskedTransitionPpoEnvCfg):
    proprio_history_frames = 1
    depth_near_m = DEPTH_NEAR_M
    depth_far_m = DEPTH_FAR_M
    depth_noise_std_m = 0.01
    depth_dropout_prob = 0.01
    depth_dr: DepthPpoRandomizationCfg = DepthPpoRandomizationCfg()
    depth_camera: D435iDepthCfg = D435iDepthCfg()
    depth_update_period_s = 1.0 / 30.0
    depth_teacher_enabled = False
    depth_training_label = "Masked Depth PPO"
    show_depth_camera = False
    show_reference_skeleton = False
    reference_skeleton_max_envs = 1
    # Current clip's root stands on the box around 65%-80%, then descends.
    # Configurable reference-time boundary, not a live standing-state detector.
    action_keep_split_fraction = 0.80
    action_keep_blend_s = 0.2
    depth_preview_max_envs = 2
    torso_flat_orientation_l2_weight = -5.0
    torso_ang_vel_xy_l2_weight = -0.2

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 128
        # Root posture penalties only in this depth PPO task's loco mask.
        self.rewards["loco_flat_orientation_l2"].weight = -5.0
        self.rewards["loco_ang_vel_xy_l2"].weight = -0.2
        # self.rewards["loco_torso_flat_orientation_l2"] = masked(RewardTermCfg(
        #     func=task.body_flat_orientation_l2, weight=self.torso_flat_orientation_l2_weight,
        #     params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])}), "loco")
        # self.rewards["loco_torso_ang_vel_xy_l2"] = masked(RewardTermCfg(
        #     func=task.body_ang_vel_xy_l2, weight=self.torso_ang_vel_xy_l2_weight,
        #     params={"asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"])}), "loco")
        # Retain the parent's privileged critic, masks, commands and resets.
        configure_depth_policy(self)
        # Auxiliary training metadata only; never part of policy/critic observations.
        self.observations.action_keep = ActionKeepObsCfg()
        self.run_name = "MaskedTransition_Depth_Start12_End100"


@configclass
class G1MaskedTransitionDepthPpoHist5EnvCfg(G1MaskedTransitionDepthPpoEnvCfg):
    proprio_history_frames = 5


@configclass
class G1MaskedTransitionDepthPpoEnvCfg_PLAY(G1MaskedTransitionDepthPpoEnvCfg):
    show_depth_camera = True
    show_reference_skeleton = True
    show_play_markers = True
    reset_randomization = False
    reset_front_only = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 2
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        # Keep the training critic schema so PPO checkpoints load strictly.
        # Neither height scans nor privileged critic data enters act_inference().


@configclass
class G1MaskedTransitionDepthPpoHist5EnvCfg_PLAY(G1MaskedTransitionDepthPpoEnvCfg_PLAY):
    proprio_history_frames = 5


class G1MaskedTransitionDepthPpoEnv(G1UnifiedDepthDaggerEnv):
    """Reuse depth caching/preview and masked-transition dynamics; no DAgger teacher."""

    def _validate_policy_contract(self):
        super()._validate_policy_contract()
        dr = self.cfg.depth_dr
        if dr.enabled and self.cfg.observations.policy.enable_corruption:
            print(f"[Depth PPO DR] sigma={self.cfg.depth_noise_std_m:g}..{dr.far_noise_std_m:g} m, "
                  f"pixel/edge/patch drop={self.cfg.depth_dropout_prob:g}/{dr.edge_dropout_prob:g}/"
                  f"{dr.patch_dropout_prob:g}, blur={dr.blur_prob:g}, OOD={dr.ood_frame_prob:g} per capture.")
        else:
            print("[Depth PPO DR] Extra depth randomization disabled.")
        required = {"height_scan", "base_lin_vel", "group", "masks", "goal", "reference"}
        if not required.issubset(self.observation_manager.active_terms["critic"]):
            raise RuntimeError("Depth PPO requires the masked-transition privileged critic.")

    def step(self, action):
        result = super().step(action)
        # Current-state diagnostics, split using the same stage weights as the loss.
        weights = task.action_keep_stage_weights(self)
        target = task.reference_targets(self)
        data = self.scene["robot"].data
        root_error = (data.root_pos_w - target["root_pos"]).norm(dim=-1)
        joint_error = (data.joint_pos - target["joint_pos"]).square().mean(-1).sqrt()
        logs = self.extras.setdefault("step", {})
        for index, stage in enumerate(("early", "late")):
            weight = weights[:, index]
            denominator = weight.sum().clamp_min(1)
            logs[f"ActionKeep/{stage}_root_error_m"] = (root_error * weight).sum() / denominator
            logs[f"ActionKeep/{stage}_joint_rmse_rad"] = (joint_error * weight).sum() / denominator
            logs[f"ActionKeep/{stage}_fraction"] = weight.mean()
        return result
