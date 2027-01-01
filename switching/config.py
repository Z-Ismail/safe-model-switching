"""Settings, read from one TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Model:
    name: str
    litellm: str  # the name LiteLLM knows it by
    input_price: float  # dollars per million tokens
    output_price: float
    base_url: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def price(self):
        return self.input_price + self.output_price


@dataclass(frozen=True)
class Kind:
    name: str
    marker: str  # "outcome": the app reports the right answer. "judge": an AI model marks.
    limit: float = 0.05
    risk: float = 0.05
    sample: float = 0.10
    watch: float = 0.05
    most_checks: int = 2000
    spend_limit: float = 50.0
    patience: float = 2.0
    drop_out_after: int = 40
    quiet: float = 1000


@dataclass(frozen=True)
class Settings:
    database: str
    expensive: str
    judge: str | None
    models: dict[str, Model]
    kinds: dict[str, Kind]
    timeout: float = 60

    @property
    def cheap(self):
        """Cheaper models, cheapest first."""
        rest = [m for m in self.models.values() if m.name not in (self.expensive, self.judge)]
        return [m.name for m in sorted(rest, key=lambda m: m.price)]


def load(path=None):
    path = path or os.environ.get("SWITCHING_CONFIG", "config.toml")
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    shared = raw.get("defaults", {})
    return Settings(
        database=os.environ.get("DATABASE_URL", raw.get("database", "")),
        expensive=raw["expensive"],
        judge=raw.get("judge"),
        timeout=raw.get("timeout", 60),
        models={n: Model(name=n, **m) for n, m in raw["models"].items()},
        kinds={n: Kind(name=n, **{**shared, **k}) for n, k in raw["kinds"].items()},
    )
