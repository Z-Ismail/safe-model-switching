"""A stand-in for the AI providers, over real HTTP, with skill and faults set from the test."""

import hashlib
import re
import time

from fastapi import FastAPI, HTTPException

app = FastAPI()
MODELS = {}  # name -> {"skill", "hard_skill", "down", "delay", "error"}


def chance(*parts):
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:6], "big") / 2**48


@app.post("/control/{name}")
def control(name: str, body: dict):
    MODELS[name] = {**MODELS.get(name, {"skill": 1.0}), **body}


@app.post("/v1/chat/completions")
def chat(body: dict):
    name, text = body["model"], body["messages"][-1]["content"]
    m = MODELS[name]
    time.sleep(m.get("delay", 0))
    if m.get("down"):
        raise HTTPException(503, "down")
    if text.startswith("Decide whether"):
        right = re.search(r"reply with (\d+)", text)[1]
        said = re.search(r"<answer>\s*(\d+)", text)[1]
        true = right == said
        error = m.get("miss", 0) if true else m.get("flatter", 0)
        reply = "yes" if true != (chance(name, text) < error) else "no"
    else:
        skill = m.get("hard_skill", m["skill"]) if "hard" in text else m["skill"]
        right = re.search(r"reply with (\d+)", text)[1]
        reply = right if chance(name, text) < skill else "0"
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": name,
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": reply}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
    }  # fmt: skip
