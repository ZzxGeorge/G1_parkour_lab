"""Stage 3 V3.2 locomotion command options and pre-reset coverage counters."""

from dataclasses import dataclass
import weakref

import torch

from .transition_sampling import EDGE, GROUND


@dataclass
class V32CommandCfg:
    # Keep the eight Fusion IDs intact. The new forward-turn category is 8.
    group_probabilities: tuple = (.10, .20, .10, .05, .15, .10, .05, .05, .20)
    hold_s: tuple = (2., 5.)
    forward_probabilities: tuple = (.15, .20, .25, .30, .10)
    forward_intervals: tuple = ((.11, .5), (.5, .8), (.8, 1.), (1., 1.2))
    forward_anchors: tuple = (.8, 1., 1.2)
    # Each row is (min vx, max vx, min |wz|, max |wz|). D/E use the fast row.
    turn_ranges: tuple = ((.4, 1.2, .35, 1.57), (.8, 1.2, .6, 1.2))
    fast_turn_fraction: float = .5
    sequence_fraction: float = .25
    repeat_fraction: float = .10
    sequence_probabilities: tuple = (.15, .15, .10, .30, .30)
    turn_segment_s: tuple = (1.5, 2.5)


class CommandCoverage:
    """Count only commands consumed by an action, before Isaac's reset or resampling."""

    def __init__(self, term):
        self.term = weakref.proxy(term)
        self.starts = torch.zeros_like(term.group)
        self.rows = []

    def record_step(self, fall, wrong):
        term = self.term
        s, seq, segment = term.stage, term.sequence, term.segment
        ground = s.loco & (s.loco_type == GROUND)
        first = term.age_steps == 0
        # A later task can run a timed segment outside the A-E sequence table.
        ordinary = s.loco & (s.loco_type != EDGE) & (segment < 0) & first
        started = ground & (seq >= 0) & (segment == 0) & first
        last = (segment + 1 == term._lengths[seq]) & (term.age_steps + 1 == term.duration_steps)
        completed = ground & (seq >= 0) & last & ~fall & ~wrong
        self.starts.masked_fill_(s.tick == 1, 0)
        self.starts.add_(started)
        ended = s.done & ground
        # Classify the delivered command, including changes due to platform
        # projection, edge limits and the five continuous-motion sequences.
        x, y, w = term.vel_command_b.unbind(1)
        zero_x, zero_y, straight = x.abs() < 1.e-6, y.abs() < 1.e-6, w.abs() < 1.e-6
        actual = torch.where(term.group == 3, 3, 4)
        actual = torch.where(zero_x & zero_y, torch.where(straight, 0, 2), actual)
        actual = torch.where(~zero_x & zero_y & straight, torch.where(x > 0., 1, 5), actual)
        actual = torch.where(zero_x & ~zero_y & straight, torch.where(y > 0., 6, 7), actual)
        thresholds = s.v3.walk_bc
        actual.masked_fill_((x >= thresholds.turn_vx) & (w.abs() >= thresholds.turn_wz), 8)
        self.rows.append(torch.stack((
            term.group.masked_fill(~ordinary, -1), actual.masked_fill(~s.loco, -1),
            seq.masked_fill(~started, -1), seq.masked_fill(~completed, -1),
            ended, ended & (self.starts >= 2),
        ), 1))

    def rollout_metrics(self):
        if not self.rows:
            return {}
        draws, sent, starts, completed, episodes, multiple = torch.cat(self.rows).unbind(1)
        self.rows.clear()
        metrics = {}

        def histogram(values, size):
            counts = torch.zeros(size + 1, device=values.device)
            counts.scatter_add_(0, values + 1, torch.ones_like(values, dtype=counts.dtype))
            return counts[1:]  # -1 is the excluded sample

        names = self.term.group_names
        for source, values in (("ordinary", draws), ("sent", sent)):
            count = histogram(values, len(names))
            total = count.sum()
            metrics[f"V32/commands/{source}_count"] = total
            for name, ratio in zip(names, count / total.clamp_min(1)):
                metrics[f"V32/commands/{source}/{name}"] = ratio
        for event, values in (("starts", starts), ("completions", completed)):
            for name, count in zip("ABCDE", histogram(values, 5)):
                metrics[f"V32/sequence/{name}/{event}"] = count
        metrics["V32/sequence/ground_episodes"] = episodes.sum()
        metrics["V32/sequence/multiple_rate"] = multiple.sum() / episodes.sum().clamp_min(1)
        return metrics
