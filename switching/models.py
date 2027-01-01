"""Calls to the AI models. Every provider goes through LiteLLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import Model, Settings


@dataclass
class Answer:
    model: str
    text: str | None
    cost: float
    ok: bool

    def to_json(self):
        return asdict(self)


class Models:
    def __init__(self, settings: Settings):
        self.settings = settings

    def ask(self, name: str, messages: list[dict], **params) -> Answer:
        """One answer. A failure comes back as an answer with ok=False, never an exception."""
        import litellm

        model: Model = self.settings.models[name]
        try:
            got = litellm.completion(
                model=model.litellm, messages=messages, api_base=model.base_url,
                timeout=self.settings.timeout, num_retries=0, **{**model.extra, **params},
            )  # fmt: skip
            text = got.choices[0].message.content
            cost = (
                got.usage.prompt_tokens * model.input_price
                + got.usage.completion_tokens * model.output_price
            ) / 1e6
            return Answer(name, text, cost, bool(text and text.strip()))
        except Exception:  # noqa: BLE001  any provider failure means the same thing here
            return Answer(name, None, 0.0, False)
