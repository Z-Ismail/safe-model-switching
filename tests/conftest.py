import os
import signal
import socket
import subprocess
import sys
import time
import uuid

import httpx
import psycopg
import pytest

ADMIN = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres:pg@localhost:5433/postgres")

CONFIG = """
expensive = "big"
judge = "judge"
timeout = {timeout}

[defaults]
sample = {sample}
watch = {watch}
most_checks = 1500
quiet = {quiet}

[models]
{models}

[kinds.refunds]
marker = "outcome"

[kinds.summaries]
marker = "judge"
"""
PRICES = {"big": (5, 20), "small": (0.5, 1), "tiny": (0.1, 0.2), "judge": (0.5, 1)}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Stack:
    """A gateway, workers and pretend AI providers as separate processes, on a fresh database."""

    def __init__(self, folder, **options):
        self.ai = f"http://127.0.0.1:{free_port()}"
        self.url = f"http://127.0.0.1:{free_port()}"
        self.folder, self.processes = folder, []
        self.name = "t" + uuid.uuid4().hex[:12]
        with psycopg.connect(ADMIN, autocommit=True) as db:
            db.execute(f"CREATE DATABASE {self.name}")
        self.database = ADMIN.rsplit("/", 1)[0] + "/" + self.name
        models = "\n".join(
            f'{n} = {{litellm = "openai/{n}", input_price = {i}, output_price = {o}, '
            f'base_url = "{self.ai}/v1", extra = {{api_key = "none"}}}}'
            for n, (i, o) in PRICES.items()
        )
        options = {"sample": 1.0, "watch": 1.0, "timeout": 5, "quiet": 1000, **options}
        (folder / "config.toml").write_text(CONFIG.format(models=models, **options))
        self.env = {
            **os.environ, "DATABASE_URL": self.database, "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "SWITCHING_CONFIG": str(folder / "config.toml"),
        }  # fmt: skip
        self.run("uvicorn", "tests.fake_ai:app", "--port", self.ai.rsplit(":", 1)[1])
        self.wait(self.ai + "/openapi.json")
        for model, skill in {"big": 0.95, "small": 0.95, "tiny": 0.5, "judge": 1}.items():
            self.set(model, skill=skill)
        self.http = httpx.Client(base_url=self.url, timeout=30)
        self.gateway = self.start_gateway()

    def run(self, *args):
        log = open(self.folder / f"{len(self.processes)}.log", "w")  # noqa: SIM115
        p = subprocess.Popen(
            [sys.executable, "-m", *args], env=self.env, stdout=log, stderr=subprocess.STDOUT
        )
        self.processes.append(p)
        return p

    def start_gateway(self):
        args = ("--factory", "switching.gateway:create", "--port", self.url.rsplit(":", 1)[1])
        p = self.run("uvicorn", *args, "--log-level", "warning")
        self.wait(self.url + "/healthz")
        return p

    def start_worker(self):
        return self.run("tests.run_worker")

    @staticmethod
    def wait(url):
        for _ in range(300):
            try:
                httpx.get(url, timeout=1)
                return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise TimeoutError(url)

    def set(self, model, **settings):
        httpx.post(f"{self.ai}/control/{model}", json=settings)

    def ask(self, n, kind="refunds", hard=False, outcome=True):
        text = f"{'hard ' if hard else ''}question {n}: reply with {n + 1000}"
        r = self.http.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": text}], "metadata": {"kind": kind}},
        )
        if r.status_code == 200 and outcome:
            # The check is saved just after the customer has been answered.
            for _ in range(20):
                sent = self.http.post(
                    f"/v1/outcomes/{r.json()['id']}", json={"right_answer": str(n + 1000)}
                )
                if sent.json()["used"]:
                    break
                time.sleep(0.01)
        return r

    def sql(self, query, *args):
        with psycopg.connect(self.database, autocommit=True) as db:
            cursor = db.execute(query, args)
            return cursor.fetchall() if cursor.description else None

    def serving(self, kind="refunds"):
        return self.sql("SELECT state, model FROM kinds WHERE name = %s", kind)[0]

    def until(self, test, seconds=60):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if test():
                return True
            time.sleep(0.1)
        return False

    def quiet(self):
        """Every check has been dealt with."""
        todo = "SELECT count(*) FROM checks WHERE status IN ('asking', 'marking')"
        return self.until(lambda: self.sql(todo)[0][0] == 0)

    def close(self):
        for p in self.processes:
            if p.poll() is None:
                p.send_signal(signal.SIGKILL)
            p.wait()
        with psycopg.connect(ADMIN, autocommit=True) as db:
            db.execute(f"DROP DATABASE {self.name} WITH (FORCE)")


@pytest.fixture
def stack(tmp_path):
    made = []

    def make(**options):
        made.append(Stack(tmp_path, **options))
        return made[-1]

    yield make
    for s in made:
        s.close()
