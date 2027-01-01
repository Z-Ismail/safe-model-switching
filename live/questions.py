"""Two kinds of request with answers we know, for running the whole thing on small free models.

Messages are real bank customer questions from BANKING77 (PolyAI, CC BY 4.0). The refund
sums are generated here.
"""

import json
import random
from pathlib import Path

MESSAGES = Path(__file__).with_name("messages.json")  # [message, team] pairs


def stolen(seed=0):
    """Endless messages, half of them about a lost, stolen or misused card."""
    rng = random.Random(seed)
    rows = json.loads(MESSAGES.read_text())
    yes = [text for text, team in rows if team == "stolen"]
    no = [text for text, team in rows if team != "stolen"]
    while True:
        right = rng.choice(["yes", "no"])
        text = rng.choice(yes if right == "yes" else no)
        yield (
            f'A bank customer wrote: "{text}"\n\nIs this about a lost card, a stolen card, or '
            "someone else using their card? Reply yes or no only.", right,
        )  # fmt: skip


def refunds(seed=0):
    """Endless refund sums."""
    rng = random.Random(seed)
    while True:
        shirts, caps, fee = rng.randint(1, 3), rng.randint(1, 3), rng.randint(2, 6)
        shirt, cap = rng.randint(11, 39), rng.randint(5, 25)
        yield (
            f"A customer sends back {shirts} shirts that cost £{shirt} each and {caps} caps that "
            f"cost £{cap} each. We take a £{fee} postage fee off the refund. How many pounds do "
            "they get back? Work it out in one short line, then end with the number.",
            str(shirts * shirt + caps * cap - fee),
        )


KINDS = {"stolen card alerts": stolen, "refund sums": refunds}
