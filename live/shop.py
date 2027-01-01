"""Plays the customers: sends requests to the gateway, then reports the right answers.

python -m live.shop "stolen card alerts" --seed 1 --until switched
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import httpx

from .questions import KINDS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--most", type=int, default=3000)
    p.add_argument("--until", help="stop when the kind reaches this state")
    a = p.parse_args()
    http = httpx.Client(base_url=a.url, timeout=300)
    sent = 0

    def ask(item):
        question, right = item
        r = http.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": question}], "temperature": 0,
            "max_tokens": 120, "metadata": {"kind": a.kind},
        })  # fmt: skip
        r.raise_for_status()
        for _ in range(20):
            sent = http.post(f"/v1/outcomes/{r.json()['id']}", json={"right_answer": right})
            if sent.json()["used"]:
                break
            time.sleep(0.02)
        return r.json()["model"]

    def state():
        return next(k for k in http.get("/v1/kinds").json() if k["name"] == a.kind)

    questions = islice(KINDS[a.kind](a.seed), a.most)
    with ThreadPoolExecutor(1) as pool:
        while batch := list(islice(questions, 10)):
            models = list(pool.map(ask, batch))
            sent += len(batch)
            now = state()
            while now["waiting"] > 5:  # let a slow computer catch up
                time.sleep(0.5)
                now = state()
            e = now["evidence"]
            checks = e.get("watched") or e["checks"]
            line = f"{sent:>5} requests  {now['state']:<9} answered by {models[-1]:<6}"
            print(f"{line} {checks} checks", flush=True)
            if now["state"] == a.until:
                print(now["reason"])
                break


if __name__ == "__main__":
    main()
