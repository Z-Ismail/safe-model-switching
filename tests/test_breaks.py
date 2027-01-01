"""Things going wrong on purpose, against real processes, real Postgres and real HTTP."""

import signal
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg

from .conftest import ADMIN


def ask_many(stack, start, count, **kw):
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda n: stack.ask(n, **kw), range(start, start + count)))


def ask_until(stack, state, most=1500, batch=50, start=0, **kw):
    """Send requests until the kind reaches `state`. Returns how many it took."""
    for n in range(start, start + most, batch):
        ask_many(stack, n, batch, **kw)
        stack.quiet()
        if stack.serving(kw.get("kind", "refunds"))[0] == state:
            return n + batch - start
    raise AssertionError(f"still {stack.serving()} after {most}")


def test_switches_to_a_good_cheap_model_and_back_when_it_gets_worse(stack):
    s = stack()
    s.start_worker()
    ask_until(s, "switched")
    assert s.serving() == ("switched", "small")  # tiny is cheaper but not good enough
    assert s.ask(9000).json()["model"] == "small"

    s.set("small", skill=0.6)  # the provider changes the model and tells nobody
    ask_until(s, "trial", start=10_000)
    assert s.serving() == ("trial", "big")
    moves = s.sql("SELECT from_model, to_model FROM switches ORDER BY id")
    assert moves == [("big", "small"), ("small", "big")]
    # The text of checked requests isn't kept.
    left = "SELECT count(*) FROM checks WHERE status = 'counted' AND messages IS NOT NULL"
    assert s.sql(left)[0][0] == 0


def test_customers_start_asking_harder_questions(stack):
    s = stack()
    s.set("small", skill=0.97, hard_skill=0.5)
    s.start_worker()
    ask_until(s, "switched")
    ask_until(s, "trial", start=10_000, hard=True)
    assert s.serving() == ("trial", "big")


def test_killing_workers_never_counts_a_check_twice(stack):
    """Kill -9 one of two workers again and again, before and after a switch."""
    s = stack()
    workers, asked = [s.start_worker(), s.start_worker()], 0

    def kill_and_ask(times):
        nonlocal asked
        for kill in range(times):
            ask_many(s, asked, 40)
            asked += 40
            workers[kill % 2].send_signal(signal.SIGKILL)
            workers[kill % 2].wait()
            workers[kill % 2] = s.start_worker()
            # A dead worker's claim normally runs out after five minutes.
            s.sql("UPDATE checks SET not_before = now() WHERE status IN ('asking', 'marking')")
        assert s.quiet()

    while s.serving()[0] == "trial" and asked < 1500:
        kill_and_ask(4)
    kill_and_ask(6)

    [(before, to)] = s.sql("SELECT checks, to_model FROM switches")
    assert to == s.serving()[1] == "small"
    counted = "SELECT count(*) FROM checks WHERE round = %s AND status = 'counted'"
    assert s.sql(counted, 1)[0][0] == before
    watched = s.sql("SELECT (evidence ->> 'watched')::int FROM kinds WHERE name = 'refunds'")
    assert watched[0][0] == s.sql(counted, 2)[0][0] >= 240


def test_cheap_provider_goes_down(stack):
    s = stack(watch=0.0)
    w = s.start_worker()
    ask_until(s, "switched")
    w.kill()
    s.set("small", down=True)
    answers = ask_many(s, 20_000, 30, outcome=False)
    assert {r.status_code for r in answers} == {200}
    assert {r.json()["model"] for r in answers} == {"big"}


def test_expensive_provider_goes_down_during_a_trial(stack):
    """An unproven model never answers a customer, even in an outage."""
    s = stack()
    s.start_worker()
    s.set("big", down=True)
    assert s.ask(1).status_code == 502
    s.set("big", down=False)
    assert s.ask(2).json()["model"] == "big"


def test_cheap_model_that_fails_is_marked_wrong_not_skipped(stack):
    s = stack()
    s.set("small", down=True)
    s.start_worker()
    ask_until(s, "stopped", most=300)
    assert s.serving() == ("stopped", "big")


def test_slow_cheap_model_does_not_slow_customers(stack):
    s = stack()
    s.set("small", delay=1.5)
    s.start_worker()
    waits = []
    for n in range(20):
        began = time.monotonic()
        assert s.ask(n, outcome=False).status_code == 200
        waits.append(time.monotonic() - began)
    assert max(waits) < 1.5, waits


def test_database_goes_away(stack):
    s = stack()
    s.start_worker()
    ask_until(s, "switched")
    with psycopg.connect(ADMIN, autocommit=True) as db:
        db.execute(f"ALTER DATABASE {s.name} ALLOW_CONNECTIONS false")
        db.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s", [s.name]
        )
    began = time.monotonic()
    answers = [s.ask(30_000 + n, outcome=False) for n in range(20)]
    assert {(r.status_code, r.json()["model"]) for r in answers} == {(200, "big")}
    assert time.monotonic() - began < 12


def test_ai_marker_needs_an_audit_and_is_held_to_what_it_found(stack, monkeypatch):
    from switching import audit, config, models, store

    s = stack()
    s.set("small", skill=0.97)
    w = s.start_worker()
    ask_until(s, "stopped", most=100, kind="summaries", outcome=False)  # never audited
    w.kill()
    w.wait()

    for key in ("SWITCHING_CONFIG", "DATABASE_URL"):
        monkeypatch.setenv(key, s.env[key])
    settings = config.load()
    db = store.Store(settings)
    rows = [{"question": f"audit {n}: reply with {n + 1000}", "answer": str(n + 1000)}
            for n in range(300)]  # fmt: skip
    honest = audit.run(settings, models.Models(settings), db, "summaries", rows)
    s.set("judge", flatter=0.6)
    flattering = audit.run(settings, models.Models(settings), db, "summaries", rows)
    db.close()
    assert honest["tiny"] < 0.05 < 0.2 < flattering["tiny"]
