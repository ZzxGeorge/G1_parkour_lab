"""Pre-reset Stage 3A episode scores and independent natural-start curricula."""

import math

import torch


_DIRECTIONS = ("up", "down")
_SOURCES = ("natural", "near", "ref")
_LOCO = ("ground", "platform", "edge")
_POST = ("walk", "stop", "left", "right")
_FIELDS = (
    "group", "source", "level", "post", "loco_type", "reached", "recovered", "completed",
    "fall", "wrong_edge", "timeout", "entered", "entry_vx", "entry_distance", "lead",
    "touched", "crossed", "yaw_delta", "hand", "knee", "released", "jumped", "delay_to_load",
)


class TransitionMetrics:
    """Count every ended attempt, but promote on exact windows of natural starts only.

    The level tensor is indexed at reset. An episode keeps its original level even
    if other replicas earn a promotion while it is still running.
    """

    def __init__(self, device, window=256, thresholds=(.4, .65), fixed=(-1, -1)):
        if window < 1 or len(thresholds) != 2 or len(fixed) != 2 or any(x not in (-1, 0, 1, 2) for x in fixed):
            raise ValueError("Expected a positive window and two ascent/descent levels (-1 auto or 0..2).")
        self.window = window
        self.thresholds = thresholds
        self.fixed = fixed
        self.levels = torch.tensor([max(0, x) for x in fixed], device=device, dtype=torch.long)
        self.attempts = [0, 0]
        self.successes = [0, 0]
        self.windows = [0, 0]
        self.last_rates = [0., 0.]
        self.fresh = [False, False]
        self.flat_count = self.flat_sum = 0.
        self._selection = None
        self._metrics = {}
        self._steps = []
        # Rows 0..2 retention, 3..6 post-ascent, 7 post-descent, 8 other.
        self._errors = torch.zeros(9, 3, device=device)

    @torch.no_grad()
    def record(self, row, done):
        """Copy the outgoing state on device before any asynchronous reset.

        entered, touched, crossed, reached and recovered are episode latches.
        Group 0 is locomotion. Groups 1 and 2 are ascent and descent respectively.
        """
        group = row["group"]
        phase = torch.where(group == 1, 3 + row["post"], 7)
        bucket = torch.where(group == 0, row["loco_type"], torch.where(row["post_active"], phase, 8))
        xy = row["error_xy"]
        self._errors.index_add_(0, bucket, torch.stack((torch.ones_like(xy), xy, row["error_yaw"]), 1))
        # Keep chronological order for simultaneous batches that span a window
        # boundary. Compact once per rollout, avoiding a GPU sync per control step.
        left, right = row["entry_support"].unbind(1)
        self._steps.append(torch.stack((done.flatten(), *(row[k] for k in _FIELDS), left, right), 1))

    def _advance(self, i, results):
        """Consume whole windows and carry any remainder at the same level."""
        level = int(self.levels[i])
        pos = 0
        while pos < len(results):
            n = min(self.window - self.attempts[i], len(results) - pos)
            self.attempts[i] += n
            self.successes[i] += int(results[pos:pos+n].sum())
            pos += n
            if self.attempts[i] < self.window:
                break
            self.last_rates[i] = self.successes[i] / self.window
            self.attempts[i] = self.successes[i] = 0
            self.windows[i] += 1
            self.fresh[i] = True
            if self.fixed[i] < 0 and level < 2 and self.last_rates[i] >= self.thresholds[level]:
                self.levels[i] += 1
                break  # Remaining results belong to the preceding level.

    @torch.no_grad()
    def finish_rollout(self, warmup):
        self._selection = None
        if not self._steps:
            self._metrics = {}
            return
        steps = torch.cat(self._steps)
        self._steps.clear()
        ended = steps[steps[:, 0].bool(), 1:].cpu()
        e = dict(zip((*_FIELDS, "left", "right"), ended.unbind(1), strict=True))
        errors = self._errors.cpu().clone()
        self._errors.zero_()

        # Failures win ties. Derived diagnoses (e.g. a refusal to descend) may
        # overlap these mutually exclusive terminal reasons.
        fall = e["fall"].bool()
        wrong = e["wrong_edge"].bool() & ~fall
        timeout = e["timeout"].bool() & ~fall & ~wrong
        completed = e["completed"].bool() & ~(fall | wrong | timeout)
        missed = ~(fall | wrong | timeout | completed)
        up, down, loco = e["group"] == 1, e["group"] == 2, e["group"] == 0
        recovered, crossed = e["recovered"].bool(), e["crossed"].bool()
        stats = {}

        def rates(prefix, mask, **columns):
            # No rate sample is preferable to logging a spurious failure when
            # no episode in a cohort ended this iteration.
            stats[prefix + "/attempts"] = mask.sum().float()
            if mask.any():
                for name, values in columns.items():
                    stats[prefix + "/" + name] = values[mask].float().mean()

        def velocity(prefix, idx):
            count, xy, yaw = errors[idx]
            if count:
                stats[prefix + "/error_xy"] = xy / count
                stats[prefix + "/error_yaw"] = yaw / count

        for i, direction in enumerate(_DIRECTIONS):
            prefix = "Transition/" + direction
            skill = up if i == 0 else down
            natural = skill & (e["source"] == 0)
            if not warmup:
                current = natural & (e["level"] == int(self.levels[i]))
                self._advance(i, completed[current])
            stats[prefix + "/level"] = self.levels[i].float()
            stats[prefix + "/window_attempts"] = torch.tensor(float(self.attempts[i]))
            stats[prefix + "/windows"] = torch.tensor(float(self.windows[i]))
            stats[prefix + "/last_window_success"] = torch.tensor(self.last_rates[i])
            if i == 0:
                diagnoses = dict(touch_without_recovery_rate=e["touched"].bool() & ~recovered,
                                 hand_top_rate=e["hand"], knee_top_rate=e["knee"], release_rate=e["released"])
            else:
                diagnoses = dict(refusal_rate=timeout & ~crossed, crossed_without_recovery_rate=crossed & ~recovered,
                                 cross_rate=crossed, long_flight_rate=e["jumped"])
                if (natural & recovered).any():
                    stats[prefix + "/natural/landing_to_load_s"] = e["delay_to_load"][natural & recovered].mean()
            for j, source in enumerate(_SOURCES):
                rates(prefix + "/" + source, skill & (e["source"] == j),
                      reach_rate=e["reached"], recovery_rate=recovered, success_rate=completed,
                      fall_rate=fall, wrong_edge_rate=wrong, timeout_rate=timeout, tracking_miss_rate=missed,
                      **diagnoses)
            rates(prefix + "/natural_entry", natural & e["entered"].bool(),
                  vx=e["entry_vx"], distance=e["entry_distance"], left_support=e["left"],
                  right_support=e["right"], left_lead=e["lead"] == 0, right_lead=e["lead"] == 1)

        for j, name in enumerate(_POST):
            prefix = "Transition/post/" + name
            turn = {}
            if j >= 2:
                angle = e["yaw_delta"] * (180. / math.pi)
                signed = angle if j == 2 else -angle
                turn = dict(yaw_deg=angle, turn_90_rate=(signed >= 90.) & completed)
            # A random command assigned at reset is not an attempt until the
            # agent has actually recovered on top and received that command.
            rates(prefix, up & recovered & (e["post"] == j), success_rate=completed, **turn)
            velocity(prefix, 3 + j)
        velocity("Transition/post/descent", 7)
        for j, name in enumerate(_LOCO):
            prefix = "Transition/loco/" + name
            rates(prefix, loco & (e["loco_type"] == j), fall_rate=fall, unexpected_exit_rate=e["wrong_edge"])
            velocity(prefix, j)
        self._metrics = stats

        if not warmup:
            self.flat_count += float(errors[0, 0])
            self.flat_sum += float(errors[0, 1])
            if all(self.fresh) and self.flat_count:
                self._selection = (*self.last_rates, self.flat_sum / self.flat_count)
                self.fresh = [False, False]
                self.flat_count = self.flat_sum = 0.

    def metrics(self):
        return self._metrics

    def selection(self):
        """New paired natural success rates and step-weighted ground error in m/s."""
        return self._selection

    def state_dict(self):
        return dict(window=self.window, levels=self.levels.clone(), attempts=self.attempts.copy(),
                    successes=self.successes.copy(), windows=self.windows.copy(), last_rates=self.last_rates.copy(),
                    fresh=self.fresh.copy(), flat_count=self.flat_count, flat_sum=self.flat_sum)

    def load_state_dict(self, state):
        if state["window"] != self.window:
            raise ValueError("Resume requires the original Stage 3A natural-attempt window size.")
        self.levels.copy_(state["levels"])
        for key in ("attempts", "successes", "windows", "last_rates", "fresh"):
            setattr(self, key, state[key].copy())
        self.flat_count, self.flat_sum = state["flat_count"], state["flat_sum"]
        for i, fixed in enumerate(self.fixed):
            if fixed >= 0 and fixed != int(self.levels[i]):
                self.levels[i] = fixed
                self.attempts[i] = self.successes[i] = 0
                self.fresh[i] = False
        self._steps.clear()
        self._errors.zero_()
        self._selection = None
