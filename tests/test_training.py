"""The part that remembers: resuming must give the same table as one long run, bit for bit."""

import math

import numpy as np
import pytest

from lab08_core import ShopParams, run_q_learning
import shoplearn.training as training
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, new_state, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table ``run_q_learning`` of the supplied harness ends with."""
    box = {}

    def spy_update(q, *rest):
        box["q"] = q
        q_update(q, *rest)

    run_q_learning(ShopParams(order_fixed_cost=settings.fee), 0.95, days, settings.seed,
                   epsilon_greedy, spy_update, alpha=settings.alpha,
                   alpha_half_life=settings.half_life, epsilon=settings.epsilon)
    return box["q"]


@pytest.mark.parametrize("settings, days", [
    (Settings(fee=0, seed=0), 250),
    (Settings(fee=200, seed=3), 1234),
    (Settings(fee=100, seed=7, alpha=0.3, half_life=math.inf, epsilon=0.05), 500),
])
def test_one_run_matches_run_q_learning(settings, days):
    assert np.array_equal(train(new_state(settings), days).q, reference_q(settings, days))


# A and B chosen around the 100-day episode end: the reset must survive a checkpoint.
@pytest.mark.parametrize("a, b", [(1, 1), (1, 299), (99, 1), (100, 100), (101, 57), (250, 750)])
def test_resume_equals_one_run(a, b):
    settings = Settings(fee=150, seed=11)
    one = train(new_state(settings), a + b)
    two = train(train(new_state(settings), a), b)
    assert np.array_equal(one.q, two.q)
    assert np.array_equal(one.visits, two.visits)
    assert one.days_trained == two.days_trained == a + b


def test_many_sessions_equal_one_run():
    settings = Settings(fee=50, seed=2)
    state = new_state(settings)
    for days in (13, 87, 1, 200, 99):
        state = train(state, days)
    assert np.array_equal(state.q, train(new_state(settings), 400).q)


def test_resume_does_not_replay_the_earlier_days(monkeypatch):
    settings = Settings(fee=0, seed=5)
    first = train(new_state(settings), 300)
    calls = []

    def counting_choice(*args):
        calls.append(1)
        return epsilon_greedy(*args)

    monkeypatch.setattr(training, "epsilon_greedy", counting_choice)
    train(first, 40)
    assert len(calls) == 40  # only the new days are played


def test_training_does_not_change_its_input():
    state = train(new_state(Settings(fee=0, seed=1)), 50)
    q_before = state.q.copy()
    train(state, 50)
    assert np.array_equal(state.q, q_before)


def test_days_must_be_positive():
    with pytest.raises(ValueError):
        train(new_state(Settings(fee=0, seed=0)), 0)
