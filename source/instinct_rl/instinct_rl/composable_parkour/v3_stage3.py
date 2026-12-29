"""V3 has two action modes, independent of the fixed LOCO / UP / DOWN PPO groups."""

from collections import namedtuple
from dataclasses import dataclass, field

import torch

from .joint_stage3 import JointTransitionState
from .transition_sampling import EDGE
from .transition_stage3 import TransitionState
from .v3_commands import V3CommandCfg, V3Commands
from .v3_metrics import V3Metrics, command_response
from .v3_reference import V3Reference, V3ReferenceCfg


_StepEvents = namedtuple(
    "_StepEvents", "core post recover finish completed failed fall wrong timeout unintended error_xy error_yaw response direction"
)


@dataclass
class V3Settings:
    trigger_m: tuple = (.40, .20)
    reference: V3ReferenceCfg = field(default_factory=V3ReferenceCfg)
    commands: V3CommandCfg = field(default_factory=V3CommandCfg)
    tracking_rate: float = 1.5
    recover_bonus: float = 1.
    failure_penalty: float = -1.


class V3State(JointTransitionState):
    """The command publisher commits a decision. Only advance() moves physical time."""

    metrics_type = V3Metrics
    reference_type = V3Reference
    commands_type = V3Commands

    def __init__(self, buffer, cfg, dt, limits, origin_z, robot_data, joint_config):
        super().__init__(buffer, cfg, dt, limits, origin_z, robot_data, joint_config)
        self.v3 = cfg.v3
        self.stats = self.metrics_type(self.group.device, self.cfg, dt)
        self.reference = self.reference_type(buffer.cache, buffer.link_of_interests, self.v3.reference, self.down)
        self.trigger_distance = self.vx.new_tensor(self.v3.trigger_m)[self.down.long()]
        self.core_duration = self.reference.end - self.reference.start
        self.started = self.entered  # The shared support classifier uses this for a valid outward swing.
        self.core_ticks = torch.zeros_like(self.tick)
        self.start_tick = torch.zeros_like(self.tick)
        self.post_length = torch.zeros_like(self.tick)
        self.follow_steps = round(self.cfg.follow_s / dt)
        self.turn_steps = round(self.cfg.turn_s / dt)
        self.entry_command = self.vx.new_zeros(len(self.vx), 3)
        self.root = torch.zeros_like(self.entry_command)
        self.reliable = torch.ones_like(self.loco)
        self.commands = self.commands_type(self.v3.commands, self)
        self.exhausted = torch.zeros_like(self.loco)
        self.cross_speed = torch.zeros_like(self.vx)
        self.landing_vz = torch.zeros_like(self.vx)
        self.response_ticks = torch.zeros_like(self.tick)

    def reset(self, ids, starts, local_root, heading):
        super().reset(ids, starts, local_root, heading)
        self.root[ids] = local_root
        self.entry_command[ids] = 0.
        self.start_tick[ids] = self.core_ticks[ids] = self.response_ticks[ids] = 0
        self.cross_speed[ids] = self.landing_vz[ids] = 0.
        self.post_length[ids] = self.follow_steps
        self.exhausted[ids] = self.done[ids] = False
        self.reliable[ids] = True
        self.commands.reset(ids)
        # Initial reference poses are still LOCOMOTION until a real crossing command.
        self.keep[ids, 0], self.keep[ids, 1] = 1., 0.

    def skill_command(self):
        return self.commands.command()

    def begin_action(self, command, ids=slice(None)):
        """After command publication, before observations. Idempotent, including a partial reset."""
        x, y = self.xy[ids].unbind(1)
        yaw = self.heading[ids]
        cmd = command[ids]
        toward = cmd[:, 0] * yaw.cos() - cmd[:, 1] * yaw.sin()
        trigger = (~self.loco[ids] & ~self.started[ids] & (x >= -self.trigger_distance[ids])
                   & (x <= 0.) & (y.abs() <= .5 * self.span[ids]) & (toward > 1.e-4))
        self.entry_command[ids] = torch.where(trigger[:, None], cmd, self.entry_command[ids])
        self.start_tick[ids] = torch.where(trigger, self.tick[ids], self.start_tick[ids])
        self.started[ids] |= trigger
        self.core[ids] = self.started[ids] & ~self.recovered[ids]
        self._on_entry(ids, trigger)
        # Use the live state at k, including a newly triggered NATURAL or NEAR row.
        index = self.reference.start + self.core_ticks
        trusted = self._trusted(index)
        walk = ~self.core[ids] & self.reliable[ids] & ~self.done[ids]
        self.keep[ids, 0] = walk.float()
        self.keep[ids, 1] = (self.core[ids] & trusted[ids] & (index[ids] < self.reference.end[ids])).float()
        self.amp_gate[ids] = walk.float()
        # amp_progress is one throughout V3. In particular, stand/retreat have no progress gate.

    def _on_entry(self, ids, trigger):
        """The rising edge is unique even if the command is published twice on reset."""

    def _trusted(self, index):
        return self.reference.trusted(index, self.root, self.robot_data.joint_pos, self.buffer.terrain.delta_h)

    def _failure(self, core, recover, fall, wrong):
        return fall | wrong

    def _record_outcome(self, s, core, tracked, ref, recover, finish, completed, fall, wrong):
        """Optional diagnostics before Isaac resets the outgoing episode."""

    def _record_locomotion(self, command, error_xy, error_yaw, signals, fall):
        """Optional diagnostics with the command used for this physics step."""

    def _advance_events(self, s, top, heading, measured, command):
        """Advance once before auto-reset. DAgger shares these events without PPO rewards or statistics."""
        # Snapshot the action's mode. _transfer also latches physical milestones
        # for older tasks, but its contact events must never start the V3 clock.
        core = self.started & ~self.recovered
        post = self.recovered.clone()
        self.tick.add_(1)
        self.core_ticks.add_(core)
        self.post_ticks.add_(post)
        self.root.copy_(s.root)
        self.xy.copy_(s.root[:, :2])
        self.heading.copy_(heading)
        _, cross, arrival, recover, bearing = self._transfer(s, top)
        self.cross_speed.copy_(torch.where(cross, s.velocity[:, 0], self.cross_speed))
        self.landing_vz.copy_(torch.where(arrival, s.velocity[:, 2], self.landing_vz))
        self.landing_time.copy_(torch.where(arrival, self.tick.float(), self.landing_time))
        fall = s.body_force >= self.cfg.body_contact_n
        wrong = self._wrong_edge(s)
        failed = self._failure(core, recover, fall, wrong)
        recover &= core & ~failed
        self.recovered.copy_(post | recover)
        self.core.copy_(core & ~recover)
        self._update_support(s)
        self.reliable.copy_(~self.nonwalk & (s.gravity[:, 2] < -.85))

        # Keep the original post-motion evaluation duration, but score the command
        # actually executed on each step (including short reversals and releases).
        turning = command[:, 2].abs() >= .35
        self.post_length.masked_fill_(recover & turning, self.turn_steps)
        error_xy, error_yaw, response, direction = command_response(command, measured)
        tail = post & (self.post_ticks > self.post_length - self.tail)
        self.valid_tail.add_(tail & bearing)
        self.response_ticks.add_(tail & response)
        finish = post & (self.post_ticks >= self.post_length)
        completed = finish & (self.valid_tail * 2 >= self.tail) & (self.response_ticks * 2 >= self.tail) & ~failed
        cancel = self.commands.cancelled & ~self.commands.requires_cross & ~self.started
        cancelled_end = cancel & (self.tick - self.commands.cancel_tick >= self.follow_steps)
        unintended = ~self.loco & ~self.started & (self.reached | self.crossed | (self.xy[:, 0] > 0.))
        timeout = (self.tick >= self.deadline) & ~self.recovered & ~failed & ~cancelled_end
        self.done.copy_(failed | timeout | finish | cancelled_end | unintended)
        return _StepEvents(core, post, recover, finish, completed, failed, fall, wrong, timeout, unintended,
                           error_xy, error_yaw, response, direction)

    def advance(self, s, top, heading, measured, command, regularizers):
        (core, post, recover, finish, completed, failed, fall, wrong, timeout, unintended,
         error_xy, error_yaw, response, direction) = self._advance_events(s, top, heading, measured, command)
        # The last valid post-action reference can score only once. Continuing
        # after it keeps CORE regularization and physical recovery, never Walk BC.
        index = self.reference.start + self.core_ticks
        ref = self.reference.evaluate(index, s, self.robot_data.joint_pos, self.buffer.terrain.delta_h)
        tracked = core & ref.valid
        self.exhausted |= core & (index >= self.reference.end) & ~recover
        fusion, signals = self.walk(self.support_z, self.tick == 1, self.reliable.float(), gate_bonuses=True)
        self.gait.record(self.loco & (self.loco_type != EDGE), command, error_xy, error_yaw, signals,
                         self.done, fall)
        self._record_locomotion(command, error_xy, error_yaw, signals, fall)
        w = self.cfg.rewards
        self._record_reward(dict(
            fusion_control=(.70 * self.dt * fusion).masked_fill(core, 0.),
            tracking=self.dt * self.v3.tracking_rate * tracked * ref.score,
            action_rate=self.dt * w.action_rate * regularizers[0] * core,
            limits=self.dt * w.limits * regularizers[1] * core,
            power=self.dt * w.power * regularizers[2] * core,
            recover=self.v3.recover_bonus * recover,
            failure=self.v3.failure_penalty * failed,
        ))
        self._record_outcome(s, core, tracked, ref, recover, finish, completed, fall, wrong)
        self.stats.record(self, core, post, tracked, ref.errors, completed, fall, wrong, timeout,
                          unintended, command, error_xy, error_yaw, response, direction)
        self.commands.update()
        return self.done

    def metrics(self):
        result = TransitionState.metrics(self)
        result.update(self.gait.finish(self.warmup, self.warm_left, self.selection() is not None))
        return result
