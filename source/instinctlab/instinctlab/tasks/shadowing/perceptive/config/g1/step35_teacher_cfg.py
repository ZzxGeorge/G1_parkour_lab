"""Stage 1B.3. One Step35 teacher with dynamic, alternating support."""
import torch
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass

from instinct_rl.composable_parkour.step35_metrics import Step35Metrics
from instinct_rl.composable_parkour.step35_motion import FPS
from .mirror_teacher_cfg import LocalTerminationsCfg, MirrorTeacherEnvCfg, SegmentEnd, _buffer, _configure_platforms
from .step35_buffer import Step35BufferCfg


def imitation(env, term, std, difference_type=None, combine_method=None, in_base_frame=None,
              in_relative_world_frame=None):
    """Keep the original tracking kernels and scales. Fade only imitation on the tail."""
    from instinctlab.envs.mdp.rewards import motion_reference

    params = dict(difference_type=difference_type, combine_method=combine_method,
                  in_base_frame=in_base_frame, in_relative_world_frame=in_relative_world_frame)
    value = getattr(motion_reference, term)(env, std=std, **{k: v for k, v in params.items() if v is not None})
    return value * _buffer(env).tracking_weight


def auxiliary_support(env):
    term = env._step35_end
    return term.metrics.auxiliary(term.contact.data.net_forces_w[:, term.bodies])


class Step35End(SegmentEnd):
    """The last termination runs before reward computation and automatic reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics = Step35Metrics(env.num_envs, env.device, _buffer(env).cfg.limits)
        env._step35_end = self

    def __call__(self, env):
        ref, buf = env.scene["motion_reference"], _buffer(env)
        frame = buf.source_frame_at(ref._timestamp)
        buf.tracking_weight = buf.imitation_weight(frame)
        tm = env.termination_manager
        lost = tm.get_term("base_pos_too_far") | tm.get_term("link_pos_too_far") | tm.get_term("base_pg_too_far")
        reason = torch.full_like(buf.group, -1)
        reason[frame >= buf.end_index] = 0
        # A failure at the endpoint is a true termination, never a PPO timeout.
        reason[tm.get_term("illegal_reset_contact")] = 3
        reason[lost] = 2
        reason[tm.get_term("auxiliary_support")] = 4
        reason[tm.get_term("fall")] = 1
        data, terrain = self.robot.data, buf.terrain
        score = self.metrics.update(
            buf.group, data.root_link_pos_w, data.root_link_lin_vel_w, ref.data.base_pos_w[:, 0],
            data.body_link_pos_w[:, self.feet], data.body_link_quat_w[:, self.feet],
            self.contact.data.net_forces_w[:, self.bodies], env.scene.env_origins + buf.edge_origin,
            buf.edge_basis, reason, is_full=buf.is_full, depth=terrain.depth, span=terrain.span,
            top=terrain.top, offset=terrain.offset,
        )
        score.update(terrain.snapshot())
        score.update(group=buf.group, is_full=buf.is_full.clone(), start_index=buf.start_index.clone(),
                     alpha=buf.alpha.clone(), source_frame=frame, source_s=frame / FPS,
                     phase=(frame - buf.full_start) / (buf.end_index - buf.full_start))
        env.step35_step = env.extras["step35"] = score
        return reason == 0


@configclass
class Step35TerminationsCfg(LocalTerminationsCfg):
    segment_end = None
    auxiliary_support = TerminationTermCfg(func=auxiliary_support)
    step35_end = TerminationTermCfg(func=Step35End, time_out=True)


@configclass
class Step35TeacherEnvCfg(MirrorTeacherEnvCfg):
    terminations: Step35TerminationsCfg = Step35TerminationsCfg()

    def _configure_mirror_platforms(self, ref):
        cfg = Step35BufferCfg()
        ref.motion_buffers = {"mirror": cfg}
        _configure_platforms(self.scene, cfg.settings, thickness=cfg.platform_thickness)

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Step35Mirror"
        # The buffer bounds reset displacement by actual support margins.
        self.events.reset_robot.params.update(xy_noise=0., joint_noise=0.)
        for channel in ("base_position", "base_rot", "link_pos", "link_rot", "link_lin_vel", "link_ang_vel"):
            name = channel + "_imitation_gauss"
            term = getattr(self.rewards.rewards, name)
            term.func = imitation
            term.params["term"] = name


@configclass
class Step35TeacherPlayEnvCfg(Step35TeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.sim.physx.gpu_max_rigid_contact_count = 2**20
        self.sim.physx.gpu_max_rigid_patch_count = 5 * 2**15
        self.sim.physx.gpu_collision_stack_size = 2**26
        self.observations.policy.enable_corruption = False
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.physics_material = None
        self.configure(group=0, alpha=1.)

    def configure(self, group=-1, perturb=False, terrain="square", height_delta=None, alpha=None):
        cfg = self.scene.motion_reference.motion_buffers["mirror"]
        cfg.group, cfg.rsi = group, False
        cfg.terrain, cfg.height_delta = terrain, height_delta
        cfg.variable_speed, cfg.fixed_alpha = True, alpha
        cfg.xy_noise = .01 if perturb else 0.
