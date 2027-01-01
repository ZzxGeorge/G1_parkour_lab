"""Rollout-time behavior, including teacher takeovers. Student-only evaluation is separate."""
import torch

from .step35_metrics import ALPHA_BINS, FAILURE_REASONS


TASKS = ("loco", "climb58_up", "climb58_down", "step35_up", "step35_down")
SOURCES = ("full", "rsi", "natural")
FIELDS = 26


class Stage2M1Metrics:
    def __init__(self, device):
        self.totals = torch.zeros(5, 7, device=device)
        # direction x initialization x template (original, mirror, not matched yet).
        self.steps = torch.zeros(18, FIELDS + len(FAILURE_REASONS), device=device)
        self.details = {}

    def record(self, row, done, valid, rollin, prediction, labels):
        group = row["task_group"]
        mse = torch.where(valid, (prediction - labels).square().mean(-1), 0.)
        completed = done & row["completed"]
        values = torch.stack((torch.ones_like(done), valid, rollin, mse, done, completed, done & row["fall"]), -1)
        self.totals.index_add_(0, group, values)

        # Never map Climb58 hand/knee contacts to Step35 failures. Keep unmatched natural
        # episodes in both completion and matching denominators, including early falls.
        step = group >= 3
        template = row["step35_group"]
        side = torch.where(template < 0, 2, template % 2)
        index = ((group - 3).clamp_min(0) * 3 + row["start_source"]) * 3 + side
        natural = row["start_source"] == 2
        matched = done & (~natural | row["matched"])
        distance = torch.where(natural, row["trigger_distance"], row["start_distance"])
        alpha = torch.where(matched, row["alpha"], 0.)
        counts = torch.stack((
            torch.ones_like(done), row["episode_step"] == 1, valid, rollin, mse, done, completed,
            completed & row["correct_side"], done & (row["lead"] < 0), done & row["first_foot"],
            done & row["second_foot"], done & row["aux_support"], matched,
            torch.where(matched, distance, 0.), alpha,
            matched & (alpha < .90), (alpha >= .90) & (alpha < .95), alpha >= .95,
            completed & row["follow_available"], done & row["recovered"], done & row["missed"],
            done & row["fall"], done & row["extended"], done & row["stalled"],
            done & (row["lead"] == 0), done & (row["lead"] == 1),
        ), -1)
        self.steps[:, :FIELDS].index_add_(0, index, torch.where(step[:, None], counts, 0.))
        reason = row["failure_code"]
        self.steps.index_put_((index, FIELDS + reason.clamp_min(0)), (step & done & (reason >= 0)).float(),
                              accumulate=True)

    def summary(self, probability):
        stats = {"Distill/rollin_probability": self.totals.new_tensor(probability)}
        for name, row in zip(TASKS, self.totals):
            steps, valid, rollin, mse, n, completed, fall = row
            prefix = f"Distill/{name}/"
            stats.update({prefix + "valid_fraction": valid / steps.clamp_min(1),
                          prefix + "rollin_fraction": rollin / steps.clamp_min(1),
                          prefix + "action_mse": mse / valid.clamp_min(1),
                          prefix + "episodes": n.clone(),
                          prefix + "completion_rate": completed / n.clamp_min(1),
                          prefix + "fall_rate": fall / n.clamp_min(1)})
        # One host copy. Keep the fine breakdown out of per-iteration console logs.
        self.details = {}
        for direction, totals in zip(("up", "down"), self.steps.view(2, 3, 3, -1).cpu()):
            all_steps, starts = totals.sum((0, 1))[:2].tolist()
            for source, sides in zip(SOURCES, totals):
                p = f"Step35/{direction}/{source}/"
                overall = sides.sum(0).tolist()
                self.details[p + "step_fraction"] = overall[0] / max(1, all_steps)
                self.details[p + "start_fraction"] = overall[1] / max(1, starts)
                self._rates(p, overall)
                for side, counts in zip(("original", "mirror"), sides.tolist()):
                    if counts[0]:
                        self._rates(p + side + "/", counts)
        self.totals.zero_()
        self.steps.zero_()
        return stats

    def _rates(self, prefix, values):
        (steps, _, valid, rollin, mse, n, ok, correct, unknown, first, second, aux, matched, distance,
         alpha, low, middle, high, follow, recovered, missed, fall, extended, stalled, left, right, *reasons) = values
        log = self.details
        log[prefix + "episodes"] = n
        if steps:
            log[prefix + "valid_fraction"] = valid / steps
            log[prefix + "rollin_fraction"] = rollin / steps
        if valid:
            log[prefix + "action_mse"] = mse / valid
        if not n:
            return
        for tag, count in (("completion", ok), ("completed_correct_side", correct), ("unknown_lead", unknown),
                           ("first_foot", first), ("second_foot", second), ("aux_support", aux),
                           ("left_lead", left), ("right_lead", right), ("fall", fall)):
            log[prefix + tag + "_rate"] = count / n
        natural = "/natural/" in prefix
        if natural:
            for tag, count in (("match", matched), ("missed", missed), ("extended", extended), ("stall", stalled)):
                log[prefix + tag + "_rate"] = count / n
        if first:
            log[prefix + "second_given_first"] = second / first
        if matched:
            log[prefix + ("trigger_distance" if natural else "start_distance")] = distance / matched
            log[prefix + "alpha_mean"] = alpha / matched
            for tag, count in zip(ALPHA_BINS, (low, middle, high)):
                log[prefix + "alpha_" + tag] = count / matched
        if follow:
            log[prefix + "follow_recovery_rate"] = recovered / follow
        for name, count in zip(FAILURE_REASONS[1:], reasons[1:]):
            log[prefix + "failure/" + name] = count / n
