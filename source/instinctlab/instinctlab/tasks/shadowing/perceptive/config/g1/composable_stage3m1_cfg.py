"""Stage 3M.1. One 995D student, two disjoint action clocks and one shared terrain."""

from dataclasses import field

import torch
from isaaclab.managers import EventTermCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from instinct_rl.amp_fusion.features import ENDPOINT_BODIES
from instinct_rl.composable_parkour.joint_config import environment_options
from instinct_rl.composable_parkour.stage3m1 import Prefix, Stage3M1State
from instinct_rl.composable_parkour.stage3m1_config import FRACTIONS
from instinct_rl.composable_parkour.stage3m1_step import ALIGN, Stage3M1Step, StepPPOSettings
from instinct_rl.composable_parkour.step35_motion import Step35Cache
from instinct_rl.composable_parkour.v33a1_commands import LongCommandCoverage
from instinct_rl.composable_parkour.v33c2_stage3 import V33C2State
from .composable_height_cfg import ScalarGroupCfg
from .composable_stage2m1_cfg import Stage2M1Buffer, Stage2M1BufferCfg, Stage2M1State, reset_mixed
from .composable_transition_cfg import transition_measurement
from .composable_v3_cfg import V3ObservationsCfg
from .composable_v33a1_velocity import V33A1Velocity
from .composable_v33c2_cfg import ComposableV33C2Env, ComposableV33C2EnvCfg
from .mirror_teacher_cfg import _configure_platforms
from .step35_buffer import Step35BufferCfg


class Stage3M1Buffer(Stage2M1Buffer):
    def _make_plan(self, ids):
        from instinct_rl.composable_parkour.stage3m1_eval import EvaluationPlan

        return EvaluationPlan(self.cfg.eval_cases, len(ids), self.cfg.eval_seed, ids.device)

    def _reference_groups(self, ids):
        groups = super()._reference_groups(ids)
        # Exclude both Step35 groups from the inherited Fusion command timer.
        self.sample_group = self.task_group
        return groups

    def fill_motion_data(self, env_ids, sample_timestamp, env_origins, data_buffer):
        # No tracking commands or live teacher. Only the C.2 REF reset path uses
        # fill_init_reference_state. Step35 samples its own clock inside advance.
        pass


class Stage3M1Velocity(V33A1Velocity):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mixed = env.transition
        self.stage = self.mixed.c2
        self._old = Prefix(self, self.mixed.offset)
        self.stage.command_stats = LongCommandCoverage(self._old)

    def _resample(self, env_ids):
        rows = self._ids[env_ids]
        super()._resample(rows[rows < self.mixed.offset])

    def _publish(self, ids):
        stage = self.mixed
        rows = self._ids[ids]
        if stage.offset:
            old = slice(0, stage.offset) if isinstance(ids, slice) else rows[rows < stage.offset]
            if stage.buffer.plan is None:
                super()._publish(old)
            else:
                stage.buffer.plan.publish(self.stage, self._ids[old], self.vel_command_b)
        if stage.step is not None:
            step = rows[stage.offset:] if isinstance(ids, slice) else rows[rows >= stage.offset]
            local = step - stage.offset
            self.vel_command_b[step] = stage.step.command(local, None)
            stage.publish_step()


def reset_stage3m1(env, env_ids):
    reset_mixed(env, env_ids)
    stage = env.transition
    # C.2 increments its own generation. AMP cannot join two Step35 episodes.
    stage.generation[env_ids[env_ids >= stage.offset]] += 1


def outcome(env):
    state, top, heading, measured, command, reg = transition_measurement(env)
    stage = env.transition
    result = None
    if stage.step is not None:
        k = slice(stage.offset, None)
        robot = env.scene["robot"].data
        contact = env.scene.sensors["contact_forces"].data
        bodies = env.geometry.bodies
        positions = robot.body_link_pos_w[k].index_select(1, bodies)
        feet = bodies[:2]
        result = stage.step.advance(
            env.scene.env_origins[k], robot.root_link_pos_w[k], robot.root_link_quat_w[k],
            robot.root_link_lin_vel_w[k], positions[:, :2], robot.body_link_quat_w[k].index_select(1, feet),
            robot.body_link_lin_vel_w[k].index_select(1, feet), robot.joint_pos[k],
            contact.net_forces_w[k].index_select(1, env.geometry.sensors), command[k],
            state.body_force[k] >= stage.cfg.body_contact_n,
            wrists=positions[:, 6::3], knees=positions[:, 2:4], gravity=state.gravity[k], measured=measured[k],
        )
        if getattr(stage, "align_aux_ids", None) is not None:
            # Match Isaac's undesired_contacts count using the very same force history.
            forces = contact.net_forces_w_history[k].index_select(2, stage.align_aux_ids)
            count = (forces.norm(dim=-1).amax(dim=1) > stage.contact_threshold).sum(1)
            result[1]["align_aux_contacts"] = count * (result[1]["phase"] == ALIGN)
    done = stage.advance(state, top, heading, measured, command, reg, step_result=result)
    if env.plan is not None:
        env.extras["stage3m1"] = stage.step_info
    return done


def privileged(env):
    return env.transition.privileged(env.scene["robot"].data.root_lin_vel_b)


def decision(env):
    return env.transition.decision_state()


def walk_scale(env):
    return env.transition.walk_scale


@configclass
class Stage3M1Observations(V3ObservationsCfg):
    walk_bc_scale: ScalarGroupCfg = ScalarGroupCfg(value=ObservationTermCfg(func=walk_scale))


@configclass
class ComposableStage3M1EnvCfg(ComposableV33C2EnvCfg):
    task_fractions: tuple = FRACTIONS
    step: StepPPOSettings = field(default_factory=StepPPOSettings)
    step35_teacher: Step35BufferCfg = Step35BufferCfg(terrain="late")
    step35_level: int = 2
    entry_initial_levels: tuple = (2, 2)
    height_initial_levels: tuple = (2, 2)
    size_initial_levels: tuple = (2, 2)
    evaluation: bool = False
    eval_cases: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        self.run_name = "Stage3M1_995D"
        self.scene.num_envs = 2048
        self.transition.fixed_levels = self.v3.height.fixed_levels = self.v3.size.fixed_levels = (2, 2)
        self.observations = Stage3M1Observations()
        self.observations.critic.training_state.func = privileged
        self.observations.v3_state.value.func = decision
        self.terminations.outcome = TerminationTermCfg(func=outcome)
        self.events.reset_robot = EventTermCfg(func=reset_stage3m1, mode="reset")
        self.commands.base_velocity.class_type = Stage3M1Velocity
        buffer = Stage2M1BufferCfg(class_type=Stage3M1Buffer, task_fractions=self.task_fractions)
        self.scene.motion_reference.motion_buffers = {"mirror": buffer}
        template = self.scene.platforms.rigid_objects["MirrorPlatform0"]
        _configure_platforms(self.scene, buffer.settings, template=template, thickness=buffer.platform_thickness)


@configclass
class ComposableStage3M1EnvCfg_PLAY(ComposableStage3M1EnvCfg):
    evaluation: bool = True
    fusion_loco_rewards_enabled: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.eval_cases = ("step35_up_natural",)
        self.step.evaluation = True
        self.v3.reference.up_mode = "support_linear"
        self.events.base_com = self.events.physics_material = self.events.randomize_rigid_body_mass = None
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"
        self.viewer.eye, self.viewer.lookat = (3., -3., 1.6), (0., 0., 0.)


class ComposableStage3M1Env(ComposableV33C2Env):
    def __init__(self, cfg, *args, **kwargs):
        buffer = cfg.scene.motion_reference.motion_buffers["mirror"]
        buffer.task_fractions = tuple(cfg.task_fractions)
        buffer.eval_cases, buffer.eval_seed = tuple(cfg.eval_cases), int(cfg.seed or 0)
        super().__init__(cfg, *args, **kwargs)

    def load_managers(self):
        super().load_managers()
        stage = self.transition
        contact = stage.walk.terms.get("undesired_contacts")
        if stage.step is not None and contact is not None:
            ids = self.geometry.sensors[2:]
            monitored = torch.as_tensor(contact.params["sensor_cfg"].body_ids, device=ids.device)
            stage.align_aux_ids = ids[torch.isin(ids, monitored)]
            stage.contact_threshold = contact.params["threshold"]

    def _make_transition(self, buf):
        self.plan = buf.plan
        self.step35 = None
        if buf.offset < self.num_envs:
            cache = Step35Cache(buf.isaac_joint_names, buf.link_of_interests, buf.device)
            self.step35 = buf.step35 = Stage3M1Step(
                buf.task_group[buf.offset:] == 4, cache, self.cfg.step35_teacher, self.cfg.step,
                links=buf.link_of_interests, v3=self.cfg.v3,
            )
            self.step35.eval_plan = self.plan
            slots = buf.cfg.settings.sizes
            buf.slot_map = buf.group.new_tensor([slots.index(s) for s in self.cfg.step35_teacher.settings.sizes])
        robot = self.scene["robot"]
        self.amp_endpoints = torch.tensor([robot.body_names.index(b) for b in ENDPOINT_BODIES], device=self.device)
        stage = Stage3M1State(
            buf, self.cfg, self.step_dt, self.geometry.limits, self.scene.env_origins[:, 2],
            robot.data, environment_options(self.cfg), c2_type=Stage2M1State if self.cfg.evaluation else V33C2State,
        )
        if self.cfg.v3.perturbation_enabled:
            stage.c2.write_velocity = robot.write_root_com_velocity_to_sim
        return stage
