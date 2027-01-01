"""The statistics that decide when to switch, and when to switch back.

Each check compares two answers to the same request and gives a difference between
-1 and 1: the cheap model's mark minus the expensive model's mark. The limit says
how much worse is too much, so 0.05 means 5 points in 100.

Both classes hold numpy arrays of any shape. The gateway uses one value per cheap
model, and the replay runs hundreds of simulated histories side by side. It is the
same code in both places.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _bet(mean, var, null, cap):
    """Size of the next bet: larger when past checks are clearly better than `null`."""
    gap = mean - null
    return np.clip(gap / (np.maximum(var, 1e-3) + gap**2), 0, cap / null)


@dataclass
class SwitchProof:
    """Evidence that a cheap model is no more than `limit` worse.

    A sequential test by betting. It starts with a stake of 1 and bets, check after
    check, that the cheap model is good enough. If the model is really too much worse,
    the chance the stake ever reaches 1/risk is at most `risk`, however often anyone
    looks (Ville's inequality). Sharing the risk between the cheap models on trial
    keeps the promise for all of them together.
    """

    shape: tuple
    limit: float | np.ndarray
    risk: float = 0.05
    cap: float = 0.5

    def __post_init__(self):
        self.log_stake = np.zeros(self.shape)
        self.best = np.zeros(self.shape)
        self.n = np.zeros(self.shape)
        self.total = np.zeros(self.shape)
        self.squares = np.zeros(self.shape)

    def update(self, diff, active=True):
        x = (np.asarray(diff, float) + 1) / 2
        null = (1 - self.limit) / 2
        # The bet uses past checks only. Betting on the current one would break the promise.
        mean = (self.total + 0.5) / (self.n + 1)
        var = np.maximum((self.squares + 0.5) / (self.n + 1) - mean**2, 0)
        gain = np.log1p(_bet(mean, var, null, self.cap) * (x - null))
        self.log_stake = self.log_stake + np.where(active, gain, 0)
        self.best = np.maximum(self.best, self.log_stake)
        self.n = self.n + np.where(active, 1, 0)
        self.total = self.total + np.where(active, x, 0)
        self.squares = self.squares + np.where(active, x * x, 0)

    @property
    def difference(self):
        """Average difference so far."""
        return 2 * self.total / np.maximum(self.n, 1) - 1

    def proven(self):
        share = self.shape[-1] if self.shape else 1
        return self.best >= np.log(share / self.risk)

    def hopeless(self, after=40, z=1.0):
        """Not worth paying for more checks.

        A spending rule, not a proof. Giving up early can only cost savings. It can
        never let a bad model through.
        """
        x = self.total / np.maximum(self.n, 1)
        var = np.maximum(self.squares / np.maximum(self.n, 1) - x**2, 1e-4)
        error = 2 * np.sqrt(var / np.maximum(self.n, 1))
        return (self.n >= after) & (self.difference < -np.asarray(self.limit) - z * error)

    def to_json(self):
        return {k: getattr(self, k).tolist() for k in _PROOF_STATE}

    def load(self, state):
        for k in _PROOF_STATE:
            setattr(self, k, np.array(state[k], float).reshape(self.shape))
        return self


_PROOF_STATE = ("log_stake", "best", "n", "total", "squares")


@dataclass
class DropAlarm:
    """Watches a model that already has the job, and says when it has got too bad.

    The same kind of bet, the other way round: that the model is now more than `limit`
    worse. The stake never falls below 1, so a long good record can't hide a new drop,
    and bets are sized on the latest checks only. Even for a model sitting exactly on
    the limit, false alarms are at least `quiet` checks apart on average.
    """

    shape: tuple
    limit: float
    quiet: float = 1000
    window: int = 150
    cap: float = 0.9

    def __post_init__(self):
        self.log_stake = np.zeros(self.shape)
        self.recent = np.zeros((*self.shape, 0))
        self.n = 0

    def update(self, diff):
        loss = (1 - np.asarray(diff, float)) / 2
        null = (1 + self.limit) / 2
        k, prior = self.recent.shape[-1], 10
        mean = (self.recent.sum(-1) + prior * null) / (k + prior)
        second = (np.square(self.recent).sum(-1) + prior * (null**2 + 0.05)) / (k + prior)
        bet = _bet(mean, np.maximum(second - mean**2, 0.01), null, self.cap)
        self.log_stake = np.maximum(self.log_stake, 0) + np.log1p(bet * (loss - null))
        self.recent = np.concatenate([self.recent, loss[..., None]], -1)[..., -self.window :]
        self.n += 1

    def ringing(self):
        return self.log_stake >= np.log(self.quiet)

    def to_json(self):
        return {"log_stake": self.log_stake.tolist(), "recent": self.recent.tolist(), "n": self.n}

    def load(self, state):
        self.log_stake = np.array(state["log_stake"], float).reshape(self.shape)
        self.recent = np.array(state["recent"], float).reshape((*self.shape, -1))
        self.n = state["n"]
        return self


def marker_allowance(marked, known, risk=0.01, step=0.0025):
    """How much the marker could be flattering the cheap model, worst case.

    `marked` and `known` are differences for the same requests: what the marker said, and
    the truth. Returns the smallest flattery that the audit rules out going above, with
    `risk` of being wrong. The switch then has to be proven against a tighter limit.
    """
    gap = np.asarray(marked, float) - np.asarray(known, float)
    x = (2 - gap) / 4
    for flattery in np.arange(0, 1, step):
        null = (2 - flattery) / 4
        n = np.arange(len(x))
        mean = (np.cumsum(x) - x + 0.5) / (n + 1)
        second = (np.cumsum(x * x) - x * x + 0.26) / (n + 1)
        bets = _bet(mean, np.maximum(second - mean**2, 0), null, 0.9)
        if np.cumsum(np.log1p(bets * (x - null))).max(initial=0) >= np.log(1 / risk):
            return float(flattery)
    return 1.0
