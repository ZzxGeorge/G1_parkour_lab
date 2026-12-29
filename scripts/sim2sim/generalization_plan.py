"""Deterministic test conditions. A plan can be replayed under any compatible Actor."""

from dataclasses import dataclass, replace
import math

import numpy as np

# climb_58_clip_02_retargeted.npz: obstacle_pos[2] + obstacle_size[2] / 2.
H0 = .585843026638031
NORMALS = {"+X": (1., 0.), "+Y": (0., 1.), "-Y": (0., -1.), "-X": (-1., 0.)}
PAIR_HEIGHTS = (.45, .50, .55, H0, .60, .65, .70)


@dataclass(frozen=True)
class Protocol:
    experiments: tuple = (1, 2, 3, 4, 5, 6, 7)
    trials: int = 20
    seed: int = 42
    friction: float = .6
    speed: float = .8
    lengths: tuple = (1., 1.5, 2., 2.5, 3., 4., 6., 8., 10.)
    widths: tuple = (1., 1.2, 1.5, 2., 2.5, 3., 4., 6., 8., 10.)
    heights: tuple = (.35, .40, .45, .48, .50, .52, .54, .56, H0, .60, .62, .64, .66, .68, .70, .75)
    angles: tuple = (-45., -30., -20., -15., -10., -5., 0., 5., 10., 15., 20., 30., 45.)
    sizes: tuple = (3., 6., 10.)
    exit_edges: tuple = tuple(NORMALS)
    bridge_length: float = 6.
    bridge_width: float = 3.
    up_heights: tuple = PAIR_HEIGHTS
    down_heights: tuple = PAIR_HEIGHTS
    approach_distance: float = 2.1
    exit_distance: float = 1.2
    distance_jitter: float = .15
    lateral_jitter: float = .08
    yaw_jitter_deg: float = 3.
    spawn_margin: float = .27
    warmup_s: float = .4
    post_s: float = 1.2
    response_window_s: float = .5
    up_budget_s: float = 7.
    down_budget_s: float = 5.
    via_radius: float = .30
    min_motion_fraction: float = .25
    min_bearing_fraction: float = .5

    @classmethod
    def preset(cls, scale):
        if scale == "quick":
            return replace(cls(), trials=1, lengths=(1., 3.), widths=(1., 3.), heights=(.45, H0, .70),
                           angles=(-30., 0., 30.), sizes=(3.,), up_heights=(.45, H0), down_heights=(.45, H0))
        return cls()

    def validate(self):
        if not self.experiments or not set(self.experiments) <= set(range(1, 8)):
            raise ValueError("Choose experiments 1 to 7 or all.")
        if self.trials < 1 or self.seed < 0 or not 0. < self.speed <= 1.2 or self.friction <= 0.:
            raise ValueError("Use positive trials/friction, a nonnegative seed and speed in (0, 1.2].")
        if not self.exit_edges or not set(self.exit_edges) <= NORMALS.keys():
            raise ValueError("Choose exit edges from +X,+Y,-Y,-X.")
        for name in ("lengths", "widths", "heights", "angles", "sizes", "up_heights", "down_heights"):
            values = getattr(self, name)
            if not values or not np.isfinite(values).all() or (name != "angles" and min(values) <= 0.):
                raise ValueError(f"Invalid sweep: {name}")
        if max(map(abs, self.angles)) >= 90. or min(self.bridge_length, self.bridge_width) <= 0.:
            raise ValueError("Approach angles must be within (-90, 90) and platform dimensions positive.")
        if not 0. < self.response_window_s <= self.post_s or self.warmup_s < 0.:
            raise ValueError("Invalid warm-up or response window.")


def conditions(cfg):
    """Condition names remain stable across checkpoints and experiment subsets."""
    def label(x):
        return "H0" if x == H0 else str(float(x)).removesuffix(".0")

    for exp in cfg.experiments:
        def case(name, direction, length=3., width=3., up=H0, down=H0, angle=0., edge="+X"):
            return dict(experiment=exp, condition=name, direction=direction, length=length, width=width,
                        h_up=up, h_down=down, angle_deg=angle, exit_edge=edge)

        if exp <= 4:
            field, values = (("length", cfg.lengths), ("width", cfg.widths),
                             ("height", cfg.heights), ("angle", cfg.angles))[exp - 1]
            for value in values:
                overrides = {"up": value, "down": value} if exp == 3 else {field: value}
                for direction in ("UP", "DOWN"):
                    yield case(f"{field}={label(value)} {direction}", direction, **overrides)
        elif exp in (5, 6):
            for size in cfg.sizes:
                if exp == 5:
                    yield case(f"size={label(size)}", "UP_MOTION", size, size)
                else:
                    for edge in cfg.exit_edges:
                        yield case(f"size={label(size)} exit={edge}", "CHAIN", size, size, edge=edge)
        else:
            for up in cfg.up_heights:
                for down in cfg.down_heights:
                    yield case(f"up={label(up)} down={label(down)}", "CHAIN", cfg.bridge_length,
                               cfg.bridge_width, up, down)


def _initial_state(cfg, case, noise):
    down = case["direction"] == "DOWN"
    length, width = case["length"], case["width"]
    angle = math.radians(case["angle_deg"])
    x_edge = (.5 if down else -.5) * length
    cross_track = noise[1] * min(cfg.lateral_jitter, width / 4)
    distance = cfg.exit_distance if down else cfg.approach_distance
    if down:
        # Limit the nominal ray to the usable rectangle before applying jitter.
        # A one-sided clamp would collapse repeats on the shortest platforms.
        room = (length - cfg.spawn_margin) / math.cos(angle)
        if abs(math.sin(angle)) > 1.e-8:
            room = min(room, (width / 2 - cfg.spawn_margin - abs(cross_track)) / abs(math.sin(angle)))
        distance = min(distance, room - cfg.distance_jitter)
    distance += noise[0] * cfg.distance_jitter
    if distance * math.cos(angle) <= (.20 if down else .40) or (down and width / 2 <= cfg.spawn_margin):
        raise ValueError(f"Insufficient approach room for {case['condition']}.")
    yaw = case["angle_deg"] + (0. if case["experiment"] == 4 else noise[2] * cfg.yaw_jitter_deg)
    return dict(start_x=x_edge - distance * math.cos(angle), start_y=cross_track - distance * math.sin(angle),
                start_yaw_deg=yaw, distance_m=distance, lateral_m=cross_track)


def make_plan(cfg):
    cfg.validate()
    # Common random numbers pair UP/DOWN sweeps and different checkpoints.
    noise = np.random.default_rng(cfg.seed).uniform(-1., 1., (cfg.trials, 3)).tolist()
    plan, counts = [], dict.fromkeys(range(1, 8), 0)
    for case in conditions(cfg):
        exp = case["experiment"]
        counts[exp] += 1
        for i, sample in enumerate(noise, 1):
            plan.append(dict(trial_id=f"E{exp}-{counts[exp]:03d}-{i:04d}", repetition=i,
                             **case, **_initial_state(cfg, case, sample)))
    return plan
