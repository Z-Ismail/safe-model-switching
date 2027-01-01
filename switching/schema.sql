-- One row per kind of request. Everything that decides a switch lives in this row, so a
-- check and the decision it leads to are saved together or not at all.
CREATE TABLE IF NOT EXISTS kinds (
    name      text PRIMARY KEY,
    state     text NOT NULL CHECK (state IN ('trial', 'switched', 'stopped')),
    model     text NOT NULL,                 -- who answers the customer now
    round     int  NOT NULL DEFAULT 1,       -- goes up at every change, so late checks are ignored
    trials    int  NOT NULL DEFAULT 1,
    evidence  jsonb NOT NULL,
    reason    text NOT NULL DEFAULT 'first trial',
    updated   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS requests (
    id       uuid PRIMARY KEY,
    at       timestamptz NOT NULL DEFAULT now(),
    kind     text NOT NULL,
    round    int,
    model    text NOT NULL,
    cost     numeric NOT NULL,
    seconds  real NOT NULL,
    fell_back boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS requests_kind ON requests (kind, at);

-- Sampled requests. The text is wiped once the check has been counted.
CREATE TABLE IF NOT EXISTS checks (
    id        uuid PRIMARY KEY,
    at        timestamptz NOT NULL DEFAULT now(),
    kind      text NOT NULL REFERENCES kinds (name),
    round     int  NOT NULL,
    status    text NOT NULL DEFAULT 'asking'
              CHECK (status IN ('asking', 'marking', 'counted', 'dropped')),
    messages  jsonb,
    params    jsonb NOT NULL DEFAULT '{}',   -- same settings as the customer's request
    answers   jsonb NOT NULL,                -- model -> {text, ok}
    right_answer text,
    marks     jsonb,
    spent     numeric NOT NULL DEFAULT 0,    -- paid for the check, on top of the customer's answer
    expensive_cost numeric,
    attempts  int NOT NULL DEFAULT 0,
    not_before timestamptz NOT NULL DEFAULT now(),
    note      text
);
CREATE INDEX IF NOT EXISTS checks_todo ON checks (not_before) WHERE status IN ('asking', 'marking');

CREATE TABLE IF NOT EXISTS switches (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    at         timestamptz NOT NULL DEFAULT now(),
    kind       text NOT NULL,
    round      int  NOT NULL,
    from_model text NOT NULL,
    to_model   text NOT NULL,
    checks     int  NOT NULL,
    reason     text NOT NULL,
    UNIQUE (kind, round)
);

-- How far an AI marker can flatter a cheap model, measured on questions with known answers.
CREATE TABLE IF NOT EXISTS marker_audits (
    kind      text NOT NULL,
    model     text NOT NULL,
    questions int  NOT NULL,
    allowance real NOT NULL,
    at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, model)
);

-- What was saved after paying for the checks. Requests the cheap model answered are priced at
-- the expensive model's average cost on the sampled requests of the same kind.
CREATE OR REPLACE VIEW bill AS
WITH answered AS (
    SELECT r.kind, r.model = k.expensive AS dear, count(*) AS n, sum(r.cost) AS cost
    FROM requests r JOIN (SELECT name, evidence ->> 'expensive' AS expensive FROM kinds) k
      ON k.name = r.kind
    GROUP BY 1, 2
), typical AS (
    SELECT kind, avg(expensive_cost) AS cost FROM checks
    WHERE expensive_cost IS NOT NULL GROUP BY 1
), checking AS (
    SELECT kind, sum(spent) AS cost, count(*) FILTER (WHERE status = 'counted') AS n
    FROM checks GROUP BY 1
)
SELECT a.kind,
       sum(a.n)::bigint                                        AS requests,
       coalesce(sum(a.n) FILTER (WHERE NOT a.dear), 0)::bigint AS by_cheap_model,
       sum(CASE WHEN a.dear THEN a.cost ELSE a.n * t.cost END) AS without_switching,
       sum(a.cost)                                             AS answers,
       coalesce(max(c.cost), 0)                                AS checking,
       coalesce(max(c.n), 0)                                   AS checks,
       sum(CASE WHEN a.dear THEN a.cost ELSE a.n * t.cost END)
         - sum(a.cost) - coalesce(max(c.cost), 0)              AS saved
FROM answered a LEFT JOIN typical t USING (kind) LEFT JOIN checking c USING (kind)
GROUP BY a.kind;
