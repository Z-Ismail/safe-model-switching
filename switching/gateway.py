"""The one address apps send their AI requests to. Speaks the OpenAI chat format."""

from __future__ import annotations

import logging
import os
import random
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict

from .config import load
from .models import Models
from .store import Store

log = logging.getLogger("switching.gateway")

REQUESTS = Counter("switching_requests_total", "Customer requests", ["kind", "model"])
COST = Counter("switching_answer_dollars_total", "Paid for customer answers", ["kind", "model"])
FELL_BACK = Counter(
    "switching_fell_back_total", "Cheap model failed, expensive one answered", ["kind"]
)
SECONDS = Histogram("switching_answer_seconds", "Time to answer", ["kind"])
ADDED = Histogram(
    "switching_added_seconds", "Time the gateway itself adds",
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 2),
)  # fmt: skip


class Chat(BaseModel):
    model_config = ConfigDict(extra="ignore")
    messages: list[dict]
    metadata: dict = {}
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


class Outcome(BaseModel):
    right_answer: str


def create(settings=None, store=None, models=None, sample=random.random):
    settings = settings or load()
    key = os.environ.get("GATEWAY_KEY")

    @asynccontextmanager
    async def lifespan(app):
        app.state.try_database_at = 0.0
        app.state.store = store or Store(settings)
        app.state.models = models or Models(settings)
        try:
            app.state.store.set_up()
        except Exception:
            log.exception("no database yet, everything goes to the expensive model")
        yield

    def allowed(request: Request):
        sent = request.headers.get("authorization", "").removeprefix("Bearer ")
        if key and not secrets.compare_digest(sent.encode(), key.encode()):
            raise HTTPException(401, "wrong or missing key")

    app = FastAPI(title="Safe AI model switching", lifespan=lifespan)

    @app.post("/v1/chat/completions", dependencies=[Depends(allowed)])
    def chat(body: Chat, later: BackgroundTasks):
        if body.stream:
            raise HTTPException(400, "streaming isn't supported")
        began = time.perf_counter()
        kind = settings.kinds.get(str(body.metadata.get("kind", "")))
        route = None
        if kind and time.monotonic() >= app.state.try_database_at:
            try:
                route = app.state.store.route(kind.name)
            except Exception as error:  # noqa: BLE001
                # Don't make every customer wait to find out the database is down.
                app.state.try_database_at = time.monotonic() + 5
                log.error("can't read the route, using the expensive model: %s", error)
        name = route["model"] if route else settings.expensive
        params = {"temperature": body.temperature, "max_tokens": body.max_tokens}
        params = {k: v for k, v in params.items() if v is not None}
        # Decided before anyone has seen an answer, so the sample can't lean either way.
        rate = {"trial": kind.sample, "switched": kind.watch}.get(route["state"], 0) if route else 0
        sampled = sample() < rate
        added = time.perf_counter() - began

        answers, fell_back, wasted = {}, False, 0.0
        got = app.state.models.ask(name, body.messages, **params)
        if sampled:
            answers[got.model] = {"text": got.text, "ok": got.ok}
        if not got.ok and name != settings.expensive:
            fell_back, wasted = True, got.cost
            got = app.state.models.ask(settings.expensive, body.messages, **params)
            if sampled:
                answers[got.model] = {"text": got.text, "ok": got.ok}
        if not got.ok:
            # Never fall back to a model that hasn't been proven for this kind of request.
            raise HTTPException(502, "the model didn't answer")
        got.cost += wasted

        request_id, seconds = uuid.uuid4(), time.perf_counter() - began
        label = kind.name if kind else "other"
        check = None
        if sampled:
            check = {"messages": body.messages, "params": params, "answers": answers}
        later.add_task(
            record, app, request_id, label, route and route["round"], got, seconds, fell_back, check
        )
        ADDED.observe(added)
        SECONDS.labels(label).observe(seconds)
        REQUESTS.labels(label, got.model).inc()
        COST.labels(label, got.model).inc(got.cost)
        if fell_back:
            FELL_BACK.labels(label).inc()
        return {
            "id": str(request_id),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": got.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": got.text},
                    "finish_reason": "stop",
                }
            ],
        }

    @app.post("/v1/outcomes/{request_id}", dependencies=[Depends(allowed)])
    def outcome(request_id: uuid.UUID, body: Outcome):
        return {"used": app.state.store.outcome(request_id, body.right_answer)}

    @app.get("/v1/kinds", dependencies=[Depends(allowed)])
    def kinds():
        return app.state.store.kinds()

    @app.post("/v1/kinds/{name}/trial", dependencies=[Depends(allowed)])
    def start_again(name: str):
        if name not in settings.kinds:
            raise HTTPException(404, "no such kind")
        app.state.store.start_again(name, "asked for by a person")
        return {"state": "trial"}

    @app.get("/v1/switches", dependencies=[Depends(allowed)])
    def switches():
        return app.state.store.switches()

    @app.get("/v1/bill", dependencies=[Depends(allowed)])
    def bill():
        return app.state.store.bill()

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/metrics")
    def metrics():
        return PlainTextResponse(generate_latest())

    return app


def record(app, *row):
    try:
        app.state.store.log(*row)
    except Exception:
        log.exception("request answered but not recorded")
