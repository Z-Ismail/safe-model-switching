"""Recorded marks and costs from LLMRouterBench, one row per question and model."""

from functools import cache
from pathlib import Path

import pandas as pd

MARKS = Path(__file__).parent.parent / "data" / "marks.parquet"


@cache
def marks():
    return pd.read_parquet(MARKS)


@cache
def kinds():
    return sorted(marks().kind.unique())


@cache
def trial(kind, expensive, cheaper_than=0.7):
    """Marks and average costs for one kind, for models well under the expensive one's price."""
    rows = marks()[marks().kind == kind]
    score = rows.pivot(index="question", columns="model", values="score").dropna(axis=1, how="all")
    score = score.dropna()
    cost = rows.groupby("model", observed=True).cost.mean().astype(float)
    cheap = [m for m in score if m != expensive and cost[m] < cheaper_than * cost[expensive]]
    cheap.sort(key=lambda m: cost[m])
    diff = score[cheap].to_numpy(float) - score[[expensive]].to_numpy(float)
    return {
        "cheap": cheap,
        "diff": diff,
        "score": score[cheap].to_numpy(float),
        "expensive_score": score[expensive].to_numpy(float),
        "cost": cost[cheap].to_numpy(),
        "expensive_cost": float(cost[expensive]),
        "questions": len(score),
    }


def draw(rng, questions, runs, checks):
    return rng.integers(0, questions, (runs, checks))
