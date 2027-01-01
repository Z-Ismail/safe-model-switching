"""Measure how far an AI marker flatters each cheap model, on questions with known answers.

    python -m switching.audit KIND questions.jsonl     # {"question": ..., "answer": ...} a line

Until this has been run, a kind marked by an AI model can't switch to anything.
"""

from __future__ import annotations

import json
import sys

from . import marking
from .config import load
from .models import Models
from .proof import marker_allowance
from .store import Store


def run(settings, models, store, kind, rows):
    names = [settings.expensive, *settings.cheap]
    marked, known = {n: [] for n in names}, {n: [] for n in names}
    for row in rows:
        messages = [{"role": "user", "content": row["question"]}]
        marks = {}
        for n in names:
            got = models.ask(n, messages)
            mark = marking.judge(models, settings.judge, messages, got.text)[0] if got.ok else 0.0
            marks[n] = (mark, float(got.ok and marking.matches(got.text, row["answer"])))
        if any(m is None for m, _ in marks.values()):
            continue
        for n, (mark, truth) in marks.items():
            marked[n].append(mark)
            known[n].append(truth)
    out = {}
    for n in settings.cheap:
        seen = [a - b for a, b in zip(marked[n], marked[settings.expensive], strict=True)]
        true = [a - b for a, b in zip(known[n], known[settings.expensive], strict=True)]
        out[n] = marker_allowance(seen, true, 0.01 / len(settings.cheap))
        store.save_audit(kind, n, len(seen), out[n])
    return out


def main():
    kind, path = sys.argv[1:3]
    settings = load()
    store = Store(settings)
    store.set_up()
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    for model, allowance in run(settings, Models(settings), store, kind, rows).items():
        left = settings.kinds[kind].limit - allowance
        print(f"{model}: flattered by up to {allowance:.3f}, so it is held to {left:+.3f}")
    store.start_again(kind, "marker audited")


if __name__ == "__main__":
    main()
