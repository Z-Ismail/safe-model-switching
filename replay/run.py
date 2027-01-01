"""Run every replay and write results/replay.json. Takes about a minute, and no AI calls."""

import json
import sys
from pathlib import Path

import numpy as np

from switching.proof import marker_allowance

from .data import kinds, trial
from .rules import (
    LIMIT,
    MARKER,
    MOST_CHECKS,
    RISK,
    SAMPLE,
    WATCH,
    drop,
    outcome,
    quick_look,
    running_proof,
)  # fmt: skip

OUT = Path(__file__).parent.parent / "results"
SPEND = 0.10  # never spend more on checks than this share of the kind's current bill


def saving(t, choice, switched, checks, spent, volume):
    """Share of the bill saved over `volume` requests, after paying for every check."""
    dear, cheap = t["expensive_cost"], t["cost"][choice]
    watching = WATCH * (dear + MARKER)
    left = np.maximum(volume - checks / SAMPLE, 0)
    return (switched * left * (dear - cheap - watching) - spent) / (volume * dear)


def switching(expensive, runs, seed):
    rows = []
    for kind in kinds():
        t = trial(kind, expensive)
        ok = t["diff"].mean(0) >= -LIMIT - 1e-9
        row = {
            "kind": kind, "questions": t["questions"], "models_tried": len(t["cheap"]),
            "good_enough": int(ok.sum()), "expensive_cost_per_1000": 1000 * t["expensive_cost"],
            "rules": {},
        }  # fmt: skip
        for checks in (100, 500, 2000):
            rng = np.random.default_rng(seed)
            choice, switched = quick_look(rng, t, runs, checks)
            spent = checks * (t["cost"] + MARKER).sum()
            row["rules"][f"average of {checks}"] = summary(
                t, choice, switched, np.full(runs, checks), np.full(runs, spent)
            )
        for volume in (10_000, 100_000, 1_000_000):
            rng = np.random.default_rng(seed)
            cap = SPEND * volume * t["expensive_cost"]
            most = min(MOST_CHECKS, int(volume * SAMPLE))
            got = running_proof(rng, t, runs, spend_limit=cap, most=most)
            row["rules"][f"proof at {volume}"] = summary(t, *got, volumes=(volume,))
        row["rules"]["proof"] = summary(t, *running_proof(np.random.default_rng(seed), t, runs))
        rows.append(row)
    return rows


def summary(t, choice, switched, checks, spent, volumes=(10_000, 100_000, 1_000_000)):
    wrong, cut = outcome(t, choice, switched)
    return {
        "switched": float(switched.mean()),
        "wrong": float(wrong.mean()),
        "answer_cost_cut": float(cut.mean()),
        "checks_median": float(np.median(checks)),
        "spent_mean": float(np.mean(spent)),
        "net_saving": {
            str(v): float(saving(t, choice, switched, checks, spent, v).mean()) for v in volumes
        },
        "usual_choice": t["cheap"][np.bincount(choice[switched]).argmax()]
        if switched.any()
        else None,
    }


def totals(rows):
    out = {}
    for rule in rows[0]["rules"]:
        got = [r["rules"][rule] for r in rows]
        moved, wrong = sum(g["switched"] for g in got), sum(g["wrong"] for g in got)
        out[rule] = {
            "kinds_switched": moved, "wrong_share": wrong / moved if moved else 0,
            "answer_cost_cut": float(np.mean([g["answer_cost_cut"] for g in got])),
            "net_saving": {v: float(np.mean([g["net_saving"][v] for g in got]))
                           for v in got[0]["net_saving"]},
        }  # fmt: skip
    return out


def unreliable_marker(expensive, runs, seed, error, audit=1000, copies=20):
    """Flip some marks at random, with and without allowing for it in the limit."""
    out = {}
    rng = np.random.default_rng(seed)
    got = {"ignored": [], "allowed for": []}
    for kind in kinds():
        t = trial(kind, expensive)

        def flip(x):
            x = np.repeat(x, copies, 0)
            return np.where(rng.random(x.shape) < error, 1 - x, x)

        marked = flip(t["score"]) - flip(t["expensive_score"][:, None])
        known = np.repeat(t["diff"], copies, 0)
        noisy = {**t, "diff": marked, "questions": len(marked)}
        k = len(t["cheap"])
        limits = np.empty((runs, k))
        for r in range(runs):
            pick = rng.integers(0, len(marked), audit)
            for m in range(k):
                flattery = marker_allowance(marked[pick, m], known[pick, m], 0.01 / k, 0.01)
                limits[r, m] = LIMIT - flattery
        for name, limit in (("ignored", LIMIT), ("allowed for", limits)):
            choice, switched, *_ = running_proof(rng, noisy, runs, limit=limit)
            wrong, _ = outcome(t, choice, switched)
            got[name].append((switched.mean(), wrong.mean()))
    for name, pairs in got.items():
        moved, wrong = np.sum(pairs, 0)
        out[name] = {"kinds_switched": float(moved), "wrong_share": float(wrong / max(moved, 1e-9))}
    return {"marks_flipped": error, "audit_questions": audit, **out}


DROPS = [
    ("short facts", "qwen3-235b-a22b-2507", "deepseek-v3.1-terminus"),
    ("everyday requests", "qwen3-235b-a22b-2507", "gemini-2.5-flash"),
    ("general knowledge", "deepseek-v3.1-terminus", "deepseek-v3-0324"),
    ("bug fixes in real code", "deepseek-v3.1-terminus", "intern-s1"),
]


def main(runs=400, seed=2027):
    expensive = "gpt-5"
    rows = switching(expensive, runs, seed)
    result = {
        "expensive": expensive, "limit": LIMIT, "risk": RISK, "runs": runs, "seed": seed,
        "marker_cost": MARKER, "sample": SAMPLE, "watch": WATCH, "spend_limit": SPEND,
        "kinds": rows, "totals": totals(rows),
        "marker": [unreliable_marker(expensive, 40, seed, e) for e in (0.05, 0.1, 0.2)],
        "drops": [drop(np.random.default_rng(seed), k, expensive, a, b) for k, a, b in DROPS],
    }  # fmt: skip
    OUT.mkdir(exist_ok=True)
    (OUT / "replay.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    print(f"{'rule':<20}{'kinds switched':>15}{'wrong':>9}{'net saving at 10k / 100k / 1M':>34}")
    for name, t in r["totals"].items():
        net = " / ".join(f"{v:.0%}" for v in t["net_saving"].values())
        print(f"{name:<20}{t['kinds_switched']:>12.1f}/11{t['wrong_share']:>9.1%}{net:>34}")
    for m in r["marker"]:
        print("marker", m)
    for d in r["drops"]:
        print("drop", {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()})
    for k in r["kinds"]:
        p = k["rules"]["proof"]
        print(f"{k['kind']:<28}good enough {k['good_enough']:>2}/{k['models_tried']:<3} switched "
              f"{p['switched']:.2f} wrong {p['wrong']:.3f} checks {p['checks_median']:.0f} "
              f"${p['spent_mean']:.2f} {p['usual_choice']}")  # fmt: skip


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
