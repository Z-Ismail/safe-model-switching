"""Replay each rule for switching on the recorded answers, hundreds of times over."""

import numpy as np

from switching.proof import DropAlarm, SwitchProof

from .data import draw, trial

LIMIT = 0.05
RISK = 0.025  # what a first trial gets. The gateway keeps the rest for later trials
SAMPLE = 0.10  # share of requests checked while a cheap model is on trial
WATCH = 0.05  # share checked after it takes over
PATIENCE = 2
MARKER = 0.011  # dollars to have one answer pair marked by an AI model
MOST_CHECKS = 2000


def outcome(t, choice, switched):
    """Was the chosen model really more than the limit worse?"""
    truth = t["diff"].mean(0)
    wrong = switched & (truth[choice] < -LIMIT - 1e-9)
    cost = np.where(switched, t["cost"][choice], t["expensive_cost"])
    return wrong, 1 - cost / t["expensive_cost"]


def quick_look(rng, t, runs, checks):
    """Average `checks` answers per model, then take the cheapest that looks fine."""
    looks = t["diff"][draw(rng, t["questions"], runs, checks)].mean(1) >= -LIMIT
    return looks.argmax(1), looks.any(1)


def running_proof(
    rng, t, runs, spend_limit=np.inf, most=MOST_CHECKS, give_up=(40, 1.0), cap=0.5, limit=LIMIT,
    patience=PATIENCE,
):  # fmt: skip
    """Check until something is proven, everything looks hopeless, or checks run out.

    Every cheaper model starts, and the poor ones drop out after about 40 checks. Once
    one is proven, only cheaper ones stay, and they get until `patience` times as many
    checks to prove themselves too. The cheapest proven model wins. Returns what was
    chosen, how many checks it took and what they cost in dollars.
    """
    k = len(t["cheap"])
    proof = SwitchProof((runs, k), limit, RISK, cap)
    picks = draw(rng, t["questions"], runs, most)
    alive = np.ones((runs, k), bool)
    choice, switched = np.zeros(runs, int), np.zeros(runs, bool)
    spent, checks = np.zeros(runs), np.zeros(runs)
    until = np.full(runs, np.inf)
    for i in range(most):
        spent += (alive * (t["cost"] + MARKER)).sum(1)
        checks += alive.any(1)
        proof.update(t["diff"][picks[:, i]], alive)
        won = proof.proven() & alive
        new = won.any(1)  # models are in price order, so the first one proven is cheapest
        choice[new] = won.argmax(1)[new]
        until = np.where(new & ~switched, (i + 1) * patience, until)
        switched |= new
        alive &= ~proof.hopeless(*give_up) & ~won
        alive &= ~switched[:, None] | (np.arange(k) < choice[:, None]) & (i + 1 < until)[:, None]
        alive &= (spent < spend_limit)[:, None]
        if not alive.any():
            break
    return choice, switched, checks, spent


def drop(rng, kind, expensive, approved, worse, runs=400, settle=500, most=6000):
    """Swap a worse model in behind the approved one's name, and time the alarm."""
    t = trial(kind, expensive)
    a, b = t["cheap"].index(approved), t["cheap"].index(worse)
    out = np.full(runs, np.nan)
    false = np.zeros(runs, bool)
    alarm = DropAlarm((runs,), LIMIT)
    picks = draw(rng, t["questions"], runs, settle + most)
    for i in range(settle + most):
        alarm.update(t["diff"][picks[:, i], a if i < settle else b])
        ring = alarm.ringing()
        if i < settle:
            false |= ring
        else:
            out = np.where(np.isnan(out) & ring & ~false, i - settle + 1, out)
        if i >= settle and (~np.isnan(out) | false).all():
            break
    steady = DropAlarm((runs,), LIMIT)
    picks = draw(rng, t["questions"], runs, 4000)
    rang = np.zeros(runs, bool)
    for i in range(4000):
        steady.update(t["diff"][picks[:, i], a])
        rang |= steady.ringing()
    truth = t["diff"].mean(0)
    return {
        "kind": kind,
        "approved": approved,
        "swapped_in": worse,
        "before": truth[a],
        "after": truth[b],
        "caught": float((~np.isnan(out)).mean()),
        "checks_median": float(np.nanmedian(out)) if (~np.isnan(out)).any() else None,
        "checks_95": float(np.nanpercentile(out, 95)) if (~np.isnan(out)).any() else None,
        "false_alarm_runs": float(rang.mean()),
    }
