"""Forward-speed command curriculum after RLvRL's reward-threshold curriculum.

References: https://arxiv.org/abs/2205.02824, section III-D;
https://github.com/Improbable-AI/rapid-locomotion-rl (RewardThresholdCurriculum).
RLvRL bins a (vx, yaw) grid; here only forward speed is binned. A successful
bin raises the sampling weight of every bin within `neighbor_range`.
Successful bins are deduplicated per update, so parallel copies cannot
instantly saturate a neighbor's weight.
"""

import numpy as np

RECENT_DECAY = 0.99  # Per-bin exponential window over roughly the last 100 segments.


class SpeedCurriculum:
    def __init__(self, limits, bin_width, initial_range, threshold, increment, neighbor_range,
                 min_command, min_speed_ratio):
        lo, hi = (float(x) for x in limits)
        start = np.asarray(initial_range, dtype=float)
        values = [bin_width, threshold, increment, neighbor_range, min_command, min_speed_ratio]
        if (
            not np.isfinite([lo, hi, *start, *values]).all() or not lo < hi or bin_width <= 0
            or not lo <= start[0] <= start[1] <= hi or not 0 <= threshold <= 1 or not 0 < increment <= 1
            or neighbor_range <= 0 or min_command < 0 or not 0 < min_speed_ratio <= 1
        ):
            raise ValueError("Invalid speed curriculum settings")
        self.limits = (lo, hi)
        self.threshold, self.increment, self.neighbor_range = float(threshold), float(increment), float(neighbor_range)
        self.min_command, self.min_speed_ratio = float(min_command), float(min_speed_ratio)
        edges = np.linspace(lo, hi, max(1, int(np.ceil(round((hi - lo) / bin_width, 12)))) + 1)
        self.low, self.high = edges[:-1], edges[1:]
        self.centers = (self.low + self.high) / 2
        active = (self.centers >= start[0] - 1e-12) & (self.centers <= start[1] + 1e-12)
        if not active.any():
            raise ValueError("Initial command range contains no bin center")
        self.weights = active.astype(float)
        self.trials = np.zeros(len(edges) - 1, dtype=np.int64)
        self.successes = np.zeros_like(self.trials)
        self.score_sums = np.zeros(len(self.trials))
        self.recent_trials = np.zeros(len(self.trials))
        self.recent_successes = np.zeros(len(self.trials))

    def sample(self, rng, size):
        bins = rng.choice(len(self.weights), size=size, p=self.weights / self.weights.sum())
        return rng.uniform(self.low[bins], self.high[bins]), bins

    def update(self, bins, scores, eligible, command, forward):
        """Credit completed segments. Bin -1 marks standing samples, which never count.

        A segment succeeds when it is eligible (settled long enough, no fall), its command is at least
        `min_command`, its mean forward speed reaches `min_speed_ratio` of the command (so standing still
        cannot pass), and its tracking score reaches the threshold.
        """
        bins, scores, eligible = np.asarray(bins, dtype=int), np.asarray(scores, dtype=float), np.asarray(eligible, bool)
        command, forward = np.asarray(command, dtype=float), np.asarray(forward, dtype=float)
        if not (bins.shape == scores.shape == eligible.shape == command.shape == forward.shape) or not (
            np.isfinite(scores).all() and np.isfinite(command).all() and np.isfinite(forward).all()
        ):
            raise ValueError("Invalid command-segment measurements")
        if np.any((bins < -1) | (bins >= len(self.weights))):
            raise ValueError("Command bin outside the curriculum")
        valid = bins >= 0
        successful = (eligible & (command >= self.min_command) & (forward >= self.min_speed_ratio * command)
                      & (scores >= self.threshold))[valid]
        bins, scores = bins[valid], scores[valid]
        np.add.at(self.trials, bins, 1)
        np.add.at(self.score_sums, bins, scores)
        np.add.at(self.successes, bins[successful], 1)
        decay = RECENT_DECAY ** np.bincount(bins, minlength=len(self.weights))
        self.recent_trials = self.recent_trials * decay + np.bincount(bins, minlength=len(self.weights))
        self.recent_successes = self.recent_successes * decay + np.bincount(bins[successful], minlength=len(self.weights))
        passed = np.unique(bins[successful])
        if len(passed):
            near = (np.abs(self.centers[:, None] - self.centers[passed]) <= self.neighbor_range + 1e-12).any(1)
            self.weights[near] = np.minimum(1.0, self.weights[near] + self.increment)

    @property
    def active_range(self):
        active = self.weights > 0
        return float(self.low[active].min()), float(self.high[active].max())

    def metrics(self):
        active = self.weights > 0
        attempts = self.trials.sum()
        # Recent success rates: cumulative counts hide a frontier opened by rare successes.
        rate = self.recent_successes / np.maximum(self.recent_trials, 1e-9)
        top = np.flatnonzero(active)[-1]
        mastered = active & (self.recent_trials >= 20) & (rate >= 0.5)
        return {
            "Curriculum/frontier_command": float(self.centers[top]),
            "Curriculum/frontier_success_rate": float(rate[top]),
            "Curriculum/mastered_command": float(self.centers[mastered].max()) if mastered.any() else 0.0,
            "Curriculum/active_bins": int(active.sum()),
            "Curriculum/segment_success_fraction": float(self.successes.sum() / max(1, attempts)),
            "Curriculum/mean_score": float(self.score_sums.sum() / max(1, attempts)),
            "Curriculum/completed_segments": int(attempts),
        }

    def _contract(self):
        return {
            "kind": "forward_speed", "limits": list(self.limits), "bins": len(self.weights),
            "threshold": self.threshold, "increment": self.increment, "neighbor_range": self.neighbor_range,
            "min_command": self.min_command, "min_speed_ratio": self.min_speed_ratio,
        }

    def state_dict(self):
        return {**self._contract(), "weights": self.weights.tolist(), "trials": self.trials.tolist(),
                "successes": self.successes.tolist(), "score_sums": self.score_sums.tolist()}

    def load_state_dict(self, state):
        if any(state.get(k) != v for k, v in self._contract().items()):
            raise ValueError("Checkpoint curriculum configuration mismatch; start a new run")
        arrays = {key: np.asarray(state[key], dtype=float) for key in ("weights", "trials", "successes", "score_sums")}
        if any(value.shape != getattr(self, key).shape or not np.isfinite(value).all() for key, value in arrays.items()):
            raise ValueError("Invalid curriculum checkpoint arrays")
        w, trials, successes = arrays["weights"], arrays["trials"], arrays["successes"]
        if (
            np.any((w < 0) | (w > 1)) or w.sum() <= 0 or np.any(trials < 0) or np.any(successes < 0)
            or np.any(successes > trials) or np.any(trials != np.floor(trials)) or np.any(successes != np.floor(successes))
        ):
            raise ValueError("Invalid curriculum weights or counts")
        for key, value in arrays.items():
            getattr(self, key)[:] = value
