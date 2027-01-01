"""Takes one finished check and decides what, if anything, should change.

No database and no network, so every rule here can be tested on its own.
"""

from __future__ import annotations

import numpy as np

from .config import Kind
from .proof import DropAlarm, SwitchProof


def start(kind: Kind, expensive, cheap, allowances, trials=1):
    """Evidence for a fresh trial. `allowances` maps a model to how far the marker flatters it.

    The risk is shared out over every trial this kind will ever have: 1/2 of it for the
    first, 1/6 for the second, 1/12 for the third. They add up to the whole, so trying
    again and again can't wear the promise away.
    """
    trusted = [kind.marker == "outcome" or m in allowances for m in cheap]
    limits = [kind.limit - allowances.get(m, 0) for m in cheap]
    return {
        "expensive": expensive, "models": cheap, "limits": limits,
        "risk": kind.risk / (trials * (trials + 1)), 
        # An AI marker that was never audited can't put a model forward.
        "alive": trusted,
        "proof": _proof(limits, 1).to_json(),
        "checks": 0, "spent": 0.0, "winner": None,
        "until": None,
    }  # fmt: skip


def _proof(limits, risk):
    return SwitchProof((len(limits),), np.maximum(np.array(limits, float), -0.99), risk)


def trial(kind: Kind, e, marks, spent):
    """Add a check to a trial. Returns the evidence, a decision or None, and the reason."""
    dear = marks[e["expensive"]]
    # A model that hasn't answered this request stays as it was.
    alive = [a and m in marks for a, m in zip(e["alive"], e["models"], strict=True)]
    diff = [marks.get(m, 0) - dear for m in e["models"]]
    proof = _proof(e["limits"], e["risk"]).load(e["proof"])
    proof.update(diff, alive)
    e = {**e, "proof": proof.to_json(), "checks": e["checks"] + 1, "spent": e["spent"] + spent}

    proven, hopeless = proof.proven(), proof.hopeless(kind.drop_out_after)
    won = [i for i, a in enumerate(e["alive"]) if a and proven[i]]
    if won:
        e["winner"] = e["models"][won[0]]
        e["until"] = e["until"] or e["checks"] * kind.patience
    best = e["models"].index(e["winner"]) if e["winner"] else len(e["models"])
    e["alive"] = [
        bool(a and not proven[i] and not hopeless[i] and i < best) for i, a in enumerate(e["alive"])
    ]
    over = e["spent"] >= kind.spend_limit or e["checks"] >= kind.most_checks
    if e["winner"] and (not any(e["alive"]) or over or e["checks"] >= e["until"]):
        i = e["models"].index(e["winner"])
        return e, "switch", f"{e['winner']} proven within the limit, {proof.difference[i]:+.3f}"
    if not any(e["alive"]):
        return e, "stop", "no cheaper model looks good enough"
    if over:
        return e, "stop", "checking any longer would cost too much"
    return e, None, None


def watch(kind: Kind, e, marks, model):
    """Add a check for a model that has the job."""
    alarm = DropAlarm((), kind.limit, quiet=kind.quiet)
    if e.get("alarm"):
        alarm.load(e["alarm"])
    alarm.update(marks[model] - marks[e["expensive"]])
    e = {**e, "alarm": alarm.to_json(), "watched": e.get("watched", 0) + 1}
    if alarm.ringing():
        return e, "switch back", f"{model} is now more than {kind.limit:.0%} worse"
    return e, None, None
