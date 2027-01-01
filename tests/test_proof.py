import json

import numpy as np
import pytest

from switching.proof import DropAlarm, SwitchProof, marker_allowance


def differences(rng, shape, mean, agree=0.6):
    """Differences of -1, 0 or 1 with the given average, like two models marked right or wrong."""
    u = rng.random(shape)
    lose = (1 - agree - mean) / 2
    return np.where(u < lose, -1, np.where(u < lose + agree, 0, 1))


@pytest.mark.parametrize("agree", [0.4, 0.8, 0.94])
def test_a_model_sitting_on_the_limit_rarely_gets_through(agree):
    """The worst case the promise covers, looked at after every one of 2,000 checks."""
    rng = np.random.default_rng(1)
    proof = SwitchProof((4000, 1), limit=0.05, risk=0.05)
    d = differences(rng, (2000, 4000, 1), -0.05, agree)
    for x in d:
        proof.update(x)
    # Three standard errors of room for the 4,000 tries.
    assert proof.proven().mean() <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 4000)


def test_looking_at_a_plain_average_all_the_time_does_let_it_through():
    rng = np.random.default_rng(1)
    d = differences(rng, (2000, 1000), -0.05)
    average = np.cumsum(d, 0) / np.arange(1, 2001)[:, None]
    assert (average[99:] >= -0.05).any(0).mean() > 0.6


def test_an_equal_model_is_proven():
    rng = np.random.default_rng(2)
    proof = SwitchProof((200, 1), limit=0.05)
    for x in differences(rng, (3000, 200, 1), 0.0, 0.9):
        proof.update(x)
    assert proof.proven().mean() > 0.95


def test_risk_is_shared_between_candidates():
    rng = np.random.default_rng(3)
    proof = SwitchProof((2000, 10), limit=0.05, risk=0.05)
    for x in differences(rng, (1000, 2000, 10), -0.05):
        proof.update(x)
    assert proof.proven().any(1).mean() <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 2000)


def test_models_that_dropped_out_stay_as_they_were():
    proof = SwitchProof((2,), 0.05)
    proof.update([1, 1], [True, False])
    assert proof.n.tolist() == [1, 0] and proof.log_stake[1] == 0


def test_false_alarms_are_rare_even_on_the_limit():
    rng = np.random.default_rng(4)
    alarm, first = DropAlarm((500,), 0.05, quiet=200), np.full(500, 4000.0)
    for i, x in enumerate(differences(rng, (4000, 500), -0.05)):
        alarm.update(x)
        first = np.where(alarm.ringing() & (first == 4000), i + 1, first)
    assert first.mean() >= 200


def test_a_long_good_record_does_not_hide_a_drop():
    rng = np.random.default_rng(5)
    alarm = DropAlarm((100,), 0.05)
    for x in differences(rng, (3000, 100), 0.1, 0.8):
        alarm.update(x)
    assert not alarm.ringing().any()
    for x in differences(rng, (600, 100), -0.25):
        alarm.update(x)
    assert alarm.ringing().mean() > 0.95


def test_saved_state_gives_the_same_answer():
    rng = np.random.default_rng(6)
    d = differences(rng, (300, 3), 0.0)
    whole, parts = SwitchProof((3,), 0.05), SwitchProof((3,), 0.05)
    a, b = DropAlarm((), 0.05), DropAlarm((), 0.05)
    for x in d:
        whole.update(x)
        parts = SwitchProof((3,), 0.05).load(json.loads(json.dumps(parts.to_json())))
        parts.update(x)
        a.update(x[0])
        b = DropAlarm((), 0.05).load(json.loads(json.dumps(b.to_json())))
        b.update(x[0])
    assert whole.to_json() == parts.to_json()
    assert a.to_json() == b.to_json()


def test_marker_allowance_covers_the_real_flattery():
    rng = np.random.default_rng(7)
    covered = []
    for _ in range(60):
        known = differences(rng, 1500, -0.1)
        # One lost point in five goes unseen, so losses look smaller than they are.
        marked = np.where((known < 0) & (rng.random(1500) < 0.2), 0, known)
        covered.append(marker_allowance(marked, known) >= 0.2 * 0.25)
    assert np.mean(covered) >= 0.95
    assert marker_allowance(known, known) < 0.02
