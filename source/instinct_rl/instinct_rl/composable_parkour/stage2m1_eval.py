"""Stage 2M.1 paired screen. The plan affects reset and the external command only."""

from collections import Counter
from statistics import mean

import torch

from .transition_sampling import DOWN, EDGE, GROUND, LOCO, NATURAL, WALK
from .v3_commands import FORWARD
from .v3_metrics import command_response
from .v321_arc import approach_geometry


LOCO_CASES = ("loco_forward", "loco_forward_turn", "loco_side", "loco_backward",
              "loco_turn", "loco_stop", "loco_withdraw")
CLIMB_CASES = tuple(f"climb58_{direction}{suffix}" for direction in ("up", "down")
                    for suffix in ("", "_short_narrow", "_arc", "_change"))
FULL = ("original", "mirror")
RSI = ("rsi_original", "rsi_mirror")
NAT = ("natural_slow", "natural", "natural_fast")
STEP_CASES = tuple(f"step35_{direction}_{suffix}" for direction in ("up", "down")
                   for suffix in (*FULL, *RSI, *NAT))
CASES = LOCO_CASES + CLIMB_CASES + STEP_CASES
GROUPS = ("all", "loco", "climb58", "step35", "step35_full", "step35_rsi", "step35_natural",
          "step35_up", "step35_down")


def select_cases(group):
    if group == "all":
        return CASES
    if group in CASES:
        return (group,)
    suffixes = {"step35_full": FULL, "step35_rsi": RSI, "step35_natural": NAT}
    if group in suffixes:
        return tuple(c for c in STEP_CASES if c.split("_", 2)[2] in suffixes[group])
    if group not in GROUPS:
        raise ValueError(f"Unknown evaluation group {group!r}. Choose from {GROUPS + CASES}")
    return tuple(c for c in CASES if c.startswith(group + "_"))


def _group(case):
    if case in LOCO_CASES:
        return LOCO
    return (3 if case in STEP_CASES else 1) + ("_down" in case)


class EvaluationPlan:
    """One replica per attempt, with all Step35 rows last for the compact reference buffer."""

    def __init__(self, cases, num_envs, seed, device):
        if not cases or num_envs % len(cases) or any(c not in CASES for c in cases):
            raise ValueError("Expected one equally sized replica block per named test case.")
        self.count = num_envs // len(cases)
        self.names = [c for c in cases for _ in range(self.count)]
        group = [_group(c) for c in self.names]
        if group != sorted(group):
            raise ValueError("Order cases by LOCO, Climb58 UP/DOWN and Step35 UP/DOWN.")

        def tensor(values):
            return torch.tensor(values, device=device, dtype=torch.long)

        self.task_group = tensor(group)
        step = [c.split("_", 2)[2] for c in self.names if c in STEP_CASES]
        self.start_source = tensor([0 if s in FULL else 1 if s in RSI else 2 for s in step])
        self.mirror = tensor([int(s.endswith("mirror")) for s in step])
        self.fixed_speed = torch.tensor([1.2 if s in FULL else {"natural_slow": .4, "natural_fast": 1.2}.get(s, .8)
                                         for s in step], device=device)
        self.case = tensor([CASES.index(c) for c in self.names])
        self.short = tensor([int(c.endswith("_short_narrow")) for c in self.names]).bool()
        self.change = tensor([int(c.endswith("_change")) for c in self.names]).bool()
        self.arc = tensor([int(c.endswith("_arc")) for c in self.names]).bool()
        self.side = (1 - 2 * (torch.arange(num_envs, device=device) % self.count % 2)).float()
        self.draws = torch.rand(num_envs, 3, generator=torch.Generator().manual_seed(seed)).to(device)
        self.arc_begin = torch.zeros_like(self.side)
        self.switch = torch.zeros_like(self.side)

    def c2_terrain(self, buf, ids):
        # slot 15 reproduces the NPZ dimensions; slot 0 is 3 x 3 m.
        t = buf.terrain
        t.slot[ids] = self.short[ids].long() * 15
        t.short_box[ids] = self.short[ids]
        t.height_bin[ids] = 2
        t.delta_h[ids] = t.yaw[ids] = t.offset[ids] = 0.

    def c2_starts(self, stage, ids, starts):
        group = self.task_group[ids]
        edge = self.case[ids] == CASES.index("loco_withdraw")
        ground = (group == LOCO) & ~edge
        u, v, w = self.draws[ids].unbind(1)
        distance = torch.where(group == DOWN, 1.2 + .5*u, 2. + .6*u)
        distance = torch.where(self.short[ids] & (group == DOWN), .30 + .10*u, distance)
        distance = torch.where(edge, .90 + .10*u, distance)
        buf = stage.buffer
        buf.edge_origin[ids] = torch.where(ground[:, None], buf.cache.edge_origin[2], buf.edge_origin[ids])
        base = starts._replace(source=torch.full_like(group, NATURAL), level=torch.full_like(group, 2),
                               loco_type=torch.where(edge, EDGE, GROUND), post=torch.full_like(group, WALK),
                               distance=distance, lateral=.12*(v-.5), yaw=.08*(w-.5),
                               vx=torch.full_like(u, .8), wait=(group != LOCO).long()*round(.4/stage.dt))
        twist = torch.stack((base.vx, torch.zeros_like(u), .7*self.side[ids]), 1)
        trigger = stage.trigger_distance[ids]
        planned, join, _ = approach_geometry(base, trigger, twist, self.arc[ids], stage.v3.commands,
                                              torch.full_like(u, .5))
        # Schedule changes in episode time, never in policy-dependent progress.
        self.arc_begin[ids] = (distance + join).clamp_min(0.) / (.8*planned.yaw.cos())
        self.switch[ids] = (distance-trigger)/.8 + .55
        return planned

    def publish(self, stage, ids, commands):
        """Apply an identical open-loop script to every policy. Keep the C.2 physical trigger."""
        k = self.case[ids]
        side = self.side[ids]
        t = (stage.tick[ids] - stage.wait[ids]).float()*stage.dt

        def case(name):
            return k == CASES.index(name)

        loco = self.task_group[ids] == LOCO
        edge = case("loco_withdraw")
        straight = case("loco_forward")
        seconds = torch.where(straight, 10., torch.where(edge, 3., 5.))
        stage.deadline[ids] = torch.where(loco, (seconds/stage.dt).round().long(), stage.deadline[ids])
        vx = .8 * (~loco | straight | case("loco_forward_turn") | (case("loco_stop") & (t < 2.))).float()
        vx -= .4 * case("loco_backward")
        vx = torch.where(edge, .6*(t < .85) - .30*((t >= .85) & (t < 1.85)), vx)
        vy = .5*side*case("loco_side")
        wz = side*(.8*case("loco_forward_turn") + case("loco_turn").float())

        arc = self.arc[ids] & (t >= self.arc_begin[ids]) & (t < self.arc_begin[ids]+.45)
        wz += .7*side*arc
        # An UP on the shortest platform must stop, not walk off its far edge.
        stop = self.short[ids] & (self.task_group[ids] != DOWN)
        turn = self.change[ids] & (t >= self.switch[ids])
        vx.masked_fill_(turn | (stop & (t >= self.switch[ids])), 0.)
        wz = torch.where(turn, side, wz)
        commands[ids] = torch.stack((vx, vy, wz), 1) * (t >= 0)[:, None]
        stage.commands.approach[ids] = FORWARD
        stage.commands.requires_cross[ids] = ~loco
        stage.commands.cancelled[ids] = False
        stage.begin_action(commands, ids)


class FirstAttempts:
    """Score the first outgoing episode per replica, even if the env auto-resets mid-batch."""

    def __init__(self, plan, dt, *, full_only=False):
        self.plan = plan
        self.dt = dt
        device = plan.task_group.device
        full_cases = select_cases("step35_full")
        required = [not full_only or c in full_cases for c in plan.names]
        self.total = sum(required)
        self.pending = torch.tensor(required, device=device)
        self.tail = round(.5/dt)
        self.response = torch.zeros((len(plan.names), self.tail), device=device, dtype=torch.bool)
        self.previous = torch.zeros_like(plan.side)
        self.drift = torch.zeros_like(plan.side)
        self.xy = torch.zeros_like(plan.side)
        self.yaw = torch.zeros_like(plan.side)
        self.rows = []

    def step(self, row, done, tick):
        xy, yaw, response, _ = command_response(row["command"], row["measured"])
        self.response[:, (tick-1) % self.tail] = response
        self.xy += xy
        self.yaw += yaw
        heading = row["heading"]
        if tick > 1:
            delta = heading - self.previous
            self.drift += torch.atan2(delta.sin(), delta.cos())
        self.previous.copy_(heading)
        ids = (self.pending & done.flatten().bool()).nonzero(as_tuple=True)[0]
        if ids.numel():
            score = dict(row, response=self.response.float().mean(1), xy_error=self.xy/tick,
                         yaw_error=self.yaw/tick, heading_drift_deg=self.drift.rad2deg())
            # Do not read the reset robot or its reference after done.
            batch = {k: v[ids].tolist() for k, v in score.items() if isinstance(v, torch.Tensor) and v.ndim == 1}
            for i, env_id in enumerate(ids.tolist()):
                result = {k: values[i] for k, values in batch.items()}
                case = self.plan.names[env_id]
                result.update(env_id=env_id, case=case, steps=tick, success=bool(result["completed"]))
                if case in LOCO_CASES:
                    # Horizon is the desired end of LOCO. Withdrawal must not cause a platform exit.
                    false_exit = bool(result["wrong_edge"] or result["crossed"] or result["entered"])
                    result["false_exit"] = false_exit
                    result["success"] = bool(result["timeout"] and not result["fall"] and
                                             not false_exit and result["response"] >= .5)
                self.rows.append(result)
            self.pending[ids] = False
        return len(self.rows) == self.total


def _rate(rows, key):
    return mean(float(r[key]) for r in rows) if rows else None


def metrics(rows):
    """No exclusion of early falls, unknown lead, unmatched starts or missed triggers."""
    out = dict(n=len(rows), success_rate=_rate(rows, "success"), fall_rate=_rate(rows, "fall"))
    case = rows[0]["case"]
    if case in LOCO_CASES:
        out.update(response_rate=_rate(rows, "response"), mean_xy_error=_rate(rows, "xy_error"),
                   mean_yaw_error=_rate(rows, "yaw_error"), false_exit_rate=_rate(rows, "false_exit"))
        if case == "loco_forward":
            full = [r for r in rows if r["timeout"]]
            out.update(straight_finished=len(full), signed_drift_deg=_rate(full, "heading_drift_deg"),
                       abs_drift_deg=mean(abs(r["heading_drift_deg"]) for r in full) if full else None)
        return out
    out.update(recovery_rate=_rate(rows, "recovered"), timeout_rate=_rate(rows, "timeout"),
               entered_rate=_rate(rows, "entered"))
    if case in CLIMB_CASES:
        out["wrong_edge_rate"] = _rate(rows, "wrong_edge")
        return out
    from .step35_metrics import FAILURE_REASONS
    entered = [r for r in rows if r["entered"]]
    follow = [r for r in rows if r["follow_available"]]
    out.update(completed_correct_rate=mean(float(r["completed"] and r["correct_side"]) for r in rows),
               unknown_first_rate=mean(float(r["lead"] < 0) for r in rows),
               first_foot_rate=_rate(rows, "first_foot"), second_foot_rate=_rate(rows, "second_foot"),
               second_given_first=_rate([r for r in rows if r["first_foot"]], "second_foot"),
               aux_support_rate=_rate(rows, "aux_support"), mean_alpha=_rate(rows, "alpha"),
               failures=dict(Counter(FAILURE_REASONS[r["failure_code"]] for r in rows if not r["completed"])))
    if "natural" in case:
        out.update(start_distance_range=[min(r["start_distance"] for r in rows),
                                         max(r["start_distance"] for r in rows)],
                   stalled_rate=_rate(rows, "stalled"), matched_rate=_rate(rows, "matched"),
                   triggered=len(entered), success_given_trigger=_rate(entered, "success"),
                   follow_available=len(follow), recovery_given_space=_rate(follow, "recovered"))
    return out


def summarize(rows):
    result = {}
    for case in CASES:
        selected = [r for r in rows if r["case"] == case]
        if selected:
            result[case] = metrics(selected)
    for direction in ("up", "down"):
        key = f"step35_{direction}_natural"
        selected = [r for r in rows if r["case"].startswith(key)]
        if selected:
            result[key+"_all"] = metrics(selected)
    return result


def compare(baseline, result):
    """Paired changes in complete success; small screens flag drops for replication, not significance."""
    ref = {r["env_id"]: r for r in baseline["rows"]}
    deltas = {}
    for key, stats in result["metrics"].items():
        if key not in baseline["metrics"]:
            continue
        diff = stats["success_rate"] - baseline["metrics"][key]["success_rate"]
        pairs = [(r["success"], ref[r["env_id"]]["success"]) for r in result["rows"]
                 if r["case"] == key or (key.endswith("_all") and r["case"].startswith(key[:-4]))]
        deltas[key] = dict(delta=diff, gains=sum(a and not b for a, b in pairs),
                           losses=sum(b and not a for a, b in pairs))
        if key == "loco_forward":
            drift = [abs(r["heading_drift_deg"]) - abs(ref[r["env_id"]]["heading_drift_deg"])
                     for r in result["rows"] if r["case"] == key and r["timeout"] and ref[r["env_id"]]["timeout"]]
            deltas[key].update(paired_finished=len(drift), delta_abs_drift_deg=mean(drift) if drift else None)
    return dict(paired=deltas, review_drops=[k for k, v in deltas.items()
                                             if k in LOCO_CASES+CLIMB_CASES and v["delta"] <= -.05+1e-9])
