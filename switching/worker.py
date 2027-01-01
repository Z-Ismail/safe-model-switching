"""Runs the background checks. Customers never wait for anything in here."""

from __future__ import annotations

import logging
import signal
import threading
import time

from prometheus_client import Counter, Gauge, start_http_server

from . import marking
from .config import load
from .models import Models
from .store import Store

log = logging.getLogger("switching.worker")

CHECKS = Counter("switching_checks_total", "Checks finished", ["kind", "result"])
PROOF = Gauge("switching_proof", "How close the proof is, 1 means proven", ["kind", "model"])
ALARM = Gauge("switching_alarm", "How close the drop alarm is, 1 means ringing", ["kind"])
DIFFERENCE = Gauge(
    "switching_difference", "Average mark against the expensive model", ["kind", "model"]
)
ON_CHEAP = Gauge("switching_on_cheap_model", "1 when a cheap model answers", ["kind"])
WAITING = Gauge("switching_checks_waiting", "Checks not finished yet", ["kind"])
SAVED = Gauge("switching_saved_dollars", "Saved after paying for checks", ["kind"])

ATTEMPTS = 5


class Worker:
    def __init__(self, settings, store=None, models=None):
        self.settings = settings
        self.store = store or Store(settings)
        self.models = models or Models(settings)

    def step(self):
        """Do one piece of work. Returns False when there was nothing to do."""
        check = self.store.take()
        if not check:
            return False
        if check["attempts"] > ATTEMPTS:
            self.give_up(check, "too many attempts")
        elif check["status"] == "asking":
            self.ask(check)
        else:
            self.mark(check)
        return True

    def ask(self, check):
        """Get the answers the customer didn't see."""
        row = next(k for k in self.store.kinds() if k["name"] == check["kind"])
        if row["round"] != check["round"] or row["state"] == "stopped":
            self.give_up(check, "the kind moved on")
            return
        e, answers, spent = row["evidence"], dict(check["answers"]), 0.0
        expensive = e["expensive"]
        want = [expensive]
        if row["state"] == "trial":
            want += [m for m, a in zip(e["models"], e["alive"], strict=True) if a]
        else:
            want.append(row["model"])
        saved = {}
        for name in want:
            if name not in answers:
                got = self.models.ask(name, check["messages"], **check["params"])
                spent += got.cost
                answers[name] = {"text": got.text, "ok": got.ok}
                if name == expensive:
                    saved["expensive_cost"] = got.cost
        if not answers[expensive]["ok"]:
            # Nothing to compare with. This says nothing about the cheap model, so try later.
            self.store.save(check["id"], spent=spent, wait=5 * 2 ** check["attempts"])
            return
        self.store.save(
            check["id"], spent=spent, answers=answers, status="marking", attempts=0, **saved
        )

    def mark(self, check):
        kind, marks, spent = self.settings.kinds[check["kind"]], {}, 0.0
        for name, a in check["answers"].items():
            if not a["ok"]:
                marks[name] = 0.0  # no answer is a wrong answer
            elif kind.marker == "outcome":
                marks[name] = float(marking.matches(a["text"], check["right_answer"]))
            else:
                marks[name], cost = marking.judge(
                    self.models, self.settings.judge, check["messages"], a["text"]
                )
                spent += cost
        if None in marks.values():
            self.store.save(check["id"], spent=spent, wait=5 * 2 ** check["attempts"])
            return
        if spent:
            self.store.save(check["id"], spent=spent)
        decision = self.store.count(check["id"], marks)
        CHECKS.labels(kind.name, "counted").inc()
        if decision:
            log.warning("%s: %s", kind.name, decision)

    def give_up(self, check, note):
        self.store.drop(check["id"], note)
        CHECKS.labels(check["kind"], "dropped").inc()

    def report(self):
        """Refresh the gauges."""
        import numpy as np

        for row in self.store.kinds():
            e, name = row["evidence"], row["name"]
            WAITING.labels(name).set(row["waiting"])
            ON_CHEAP.labels(name).set(row["model"] != e["expensive"])
            need = np.log(len(e["models"]) / e["risk"])
            for m, best, n, total in zip(
                e["models"], e["proof"]["best"], e["proof"]["n"], e["proof"]["total"], strict=True
            ):
                PROOF.labels(name, m).set(min(best / need, 1))
                DIFFERENCE.labels(name, m).set(2 * total / n - 1 if n else 0)
            kind = self.settings.kinds.get(name)
            stake = (e.get("alarm") or {}).get("log_stake", 0)
            ALARM.labels(name).set(max(stake, 0) / np.log(kind.quiet) if kind else 0)
        for b in self.store.bill():
            SAVED.labels(b["kind"]).set(float(b["saved"] or 0))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    worker, stop = Worker(load()), threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    worker.store.set_up()
    start_http_server(9101)
    reported = 0.0
    while not stop.is_set():
        try:
            busy = worker.step()
            if time.monotonic() - reported > 2:
                worker.report()
                reported = time.monotonic()
        except Exception:
            log.exception("check failed, it will be picked up again")
            busy = False
        if not busy:
            stop.wait(0.5)


if __name__ == "__main__":
    main()
