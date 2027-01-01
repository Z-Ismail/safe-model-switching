"""Everything that touches Postgres."""

from __future__ import annotations

import uuid
from pathlib import Path

from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import decide
from .config import Settings

SCHEMA = Path(__file__).with_name("schema.sql")


class Store:
    def __init__(self, settings: Settings, size=10):
        self.settings = settings
        self.pool = ConnectionPool(
            settings.database, min_size=1, max_size=size, timeout=2, open=True,
            kwargs={"row_factory": dict_row, "connect_timeout": 2},
        )  # fmt: skip

    def close(self):
        self.pool.close()

    def set_up(self):
        with self.pool.connection(timeout=30) as db:
            db.execute("SELECT pg_advisory_xact_lock(714)")
            db.execute(SCHEMA.read_text())
            for kind in self.settings.kinds.values():
                e = decide.start(
                    kind, self.settings.expensive, self.settings.cheap, self._allowances(db, kind)
                )
                db.execute(
                    "INSERT INTO kinds (name, state, model, evidence) VALUES (%s, 'trial', %s, %s)"
                    " ON CONFLICT DO NOTHING",
                    (kind.name, self.settings.expensive, Jsonb(e)),
                )

    def _allowances(self, db, kind):
        rows = db.execute(
            "SELECT model, allowance FROM marker_audits WHERE kind = %s", (kind.name,)
        )
        return {r["model"]: r["allowance"] for r in rows}

    def route(self, kind):
        with self.pool.connection() as db:
            return db.execute(
                "SELECT state, model, round FROM kinds WHERE name = %s", (kind,)
            ).fetchone()

    def kinds(self):
        with self.pool.connection() as db:
            return db.execute(
                "SELECT k.*, (SELECT count(*) FROM checks WHERE kind = k.name AND round = k.round"
                " AND status IN ('asking', 'marking')) AS waiting FROM kinds k ORDER BY name"
            ).fetchall()

    def switches(self):
        with self.pool.connection() as db:
            return db.execute("SELECT * FROM switches ORDER BY id").fetchall()

    def bill(self):
        with self.pool.connection() as db:
            return db.execute("SELECT * FROM bill ORDER BY kind").fetchall()

    def log(self, request_id, kind, round_, answer, seconds, fell_back, check=None):
        """Record a request and, when it was sampled, queue its check in the same transaction."""
        with self.pool.connection() as db:
            db.execute(
                "INSERT INTO requests (id, kind, round, model, cost, seconds, fell_back)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (request_id, kind, round_, answer.model, answer.cost, seconds, fell_back),
            )
            if check:
                db.execute(
                    "INSERT INTO checks"
                    " (id, kind, round, messages, params, answers, expensive_cost)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        request_id, kind, round_, Jsonb(check["messages"]),
                        Jsonb(check["params"]), Jsonb(check["answers"]),
                        answer.cost if answer.model == self.settings.expensive else None,
                    ),
                )  # fmt: skip

    def outcome(self, request_id: uuid.UUID, right_answer: str):
        """The right answer, when the app finds out. False if the request wasn't sampled."""
        with self.pool.connection() as db:
            done = db.execute(
                "UPDATE checks SET right_answer = %s WHERE id = %s"
                " AND status IN ('asking', 'marking') AND right_answer IS NULL",
                (right_answer, request_id),
            )
            return done.rowcount == 1

    def take(self, hold=300):
        """Claim the next check. If this worker dies, another can have it after `hold`
        seconds."""
        with self.pool.connection() as db:
            return db.execute(
                """UPDATE checks SET attempts = attempts + 1,
                          not_before = now() + make_interval(secs => %s)
                   WHERE id = (SELECT c.id FROM checks c JOIN kinds k ON k.name = c.kind
                               WHERE c.not_before <= now() AND c.status IN ('asking', 'marking')
                                 AND (c.status = 'asking' OR c.right_answer IS NOT NULL
                                      OR c.kind <> ALL (%s))
                               ORDER BY c.at LIMIT 1 FOR UPDATE OF c SKIP LOCKED)
                   RETURNING *""",
                (hold, [k.name for k in self.settings.kinds.values() if k.marker == "outcome"]),
            ).fetchone()

    def save(self, check_id, spent=0, wait=0, **columns):
        """Save progress on a check, and hand it back after `wait` seconds."""
        sets = [sql.SQL("{} = {}").format(sql.Identifier(c), sql.Placeholder(c)) for c in columns]
        sets += [
            sql.SQL("spent = spent + %(spent)s"),
            sql.SQL("not_before = now() + make_interval(secs => %(wait)s)"),
        ]
        values = {c: Jsonb(v) if isinstance(v, dict | list) else v for c, v in columns.items()}
        with self.pool.connection() as db:
            db.execute(
                sql.SQL(
                    "UPDATE checks SET {} WHERE id = %(id)s AND status IN ('asking', 'marking')"
                ).format(sql.SQL(", ").join(sets)),
                {**values, "spent": spent, "wait": wait, "id": check_id},
            )

    def drop(self, check_id, note):
        with self.pool.connection() as db:
            db.execute(
                "UPDATE checks SET status = 'dropped', note = %s, messages = NULL, answers = '{}'"
                " WHERE id = %s AND status <> 'counted'",
                (note, check_id),
            )

    def count(self, check_id, marks):
        """Add a check to the evidence and act on it, in one transaction.

        The kind's row is locked first, so two workers can't decide at once. If anything dies
        before the commit, the check is still waiting and nothing has changed.
        """
        with self.pool.connection() as db:
            check = db.execute("SELECT * FROM checks WHERE id = %s", (check_id,)).fetchone()
            row = db.execute(
                "SELECT * FROM kinds WHERE name = %s FOR UPDATE", (check["kind"],)
            ).fetchone()
            claimed = db.execute(
                "UPDATE checks SET status = %s, marks = %s, messages = NULL, answers = '{}'"
                " WHERE id = %s AND status IN ('asking', 'marking') RETURNING spent",
                (
                    "counted" if row["round"] == check["round"] else "dropped",
                    Jsonb(marks),
                    check_id,
                ),
            ).fetchone()
            if not claimed or row["round"] != check["round"]:
                return None
            kind = self.settings.kinds[row["name"]]
            if row["state"] == "trial":
                found = decide.trial(kind, row["evidence"], marks, float(claimed["spent"]))
            else:
                found = decide.watch(kind, row["evidence"], marks, row["model"])
            evidence, decision, reason = found
            if decision:
                self._change(db, kind, row, evidence, decision, reason)
            else:
                db.execute(
                    "UPDATE kinds SET evidence = %s, updated = now() WHERE name = %s",
                    (Jsonb(evidence), kind.name),
                )
            return decision

    def _change(self, db, kind, row, evidence, decision, reason):
        expensive, trials = self.settings.expensive, row["trials"]
        checks = evidence.get("watched") or evidence["checks"]
        if decision == "switch":
            state, model = "switched", evidence["winner"]
        elif decision == "stop":
            state, model = "stopped", expensive
        else:  # switch back, or start again: the cheap models prove themselves from scratch
            state, model, trials = "trial", expensive, trials + 1
            evidence = decide.start(
                kind, expensive, self.settings.cheap, self._allowances(db, kind), trials
            )
        db.execute(
            "UPDATE kinds SET state = %s, model = %s, trials = %s, evidence = %s, reason = %s,"
            " round = round + 1, updated = now() WHERE name = %s",
            (state, model, trials, Jsonb(evidence), reason, kind.name),
        )
        db.execute(
            "INSERT INTO switches (kind, round, from_model, to_model, checks, reason)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (kind.name, row["round"] + 1, row["model"], model, checks, reason),
        )

    def start_again(self, name, reason):
        """A person asks for a fresh trial, for example after adding a model or an audit."""
        with self.pool.connection() as db:
            row = db.execute("SELECT * FROM kinds WHERE name = %s FOR UPDATE", (name,)).fetchone()
            self._change(db, self.settings.kinds[name], row, row["evidence"], "start again", reason)

    def save_audit(self, kind, model, questions, allowance):
        with self.pool.connection() as db:
            db.execute(
                "INSERT INTO marker_audits (kind, model, questions, allowance)"
                " VALUES (%s, %s, %s, %s) ON CONFLICT (kind, model) DO UPDATE"
                " SET questions = excluded.questions, allowance = excluded.allowance, at = now()",
                (kind, model, questions, allowance),
            )
