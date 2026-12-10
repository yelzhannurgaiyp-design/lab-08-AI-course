"""Q-learning that can stop and continue.

``Trainer`` runs the same loop as ``lab08_core.run_q_learning``, step for step, but keeps
everything the loop needs in one object (``TrainingState``). That object can be written to a
checkpoint and read back, so that training A days, stopping, and training B more days gives the
same table, bit for bit, as training A + B days in one go, without replaying the first A days.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from .learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. A resume must use exactly the same settings."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def params(self) -> ShopParams:
        """The shop: the lecture shop with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the training loop needs to take its next step.

    Attributes:
        settings: The run's settings.
        days_trained: Days trained over all sessions so far.
        q: The table, shape (11, 11), ``-inf`` on orders that do not fit.
        visits: How many times each (state, action) pair was updated (sets the step size).
        env_state: ``InventoryEnv.get_state()``: stock, day of the episode, demand generator.
        agent_rng_state: State of the agent's own exploration generator.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env_state: dict[str, Any]
    agent_rng_state: dict[str, Any] = field(repr=False)


def new_state(settings: Settings) -> TrainingState:
    """The state before the first day, seeded exactly as ``run_q_learning`` seeds it."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    return TrainingState(settings, 0, q, np.zeros(mask.shape, dtype=np.int64),
                         env.get_state(), agent_rng.bit_generator.state)


def train(state: TrainingState, days: int) -> TrainingState:
    """Continue training for ``days`` more days and return the new state.

    The loop body is the one of ``run_q_learning``: choose, step, step size from the visit
    count, update, and reset the shop when the 100-day episode is cut off (the update of that
    last day still bootstraps from the stock it ended with).
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    s = state.settings
    params = s.params()
    mask = legal_mask(params)
    q = state.q.copy()
    visits = state.visits.copy()
    env = InventoryEnv(params)
    env.set_state(state.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = state.agent_rng_state
    current = env.get_state()["stock"]
    for _ in range(days):
        action = int(epsilon_greedy(q, current, s.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[current, action] / s.half_life)
        visits[current, action] += 1
        q_update(q, current, action, reward, next_state, step, GAMMA, mask)
        current = next_state
        if terminated or truncated:
            current, _ = env.reset()  # seed=None keeps the demand stream going
    return TrainingState(s, state.days_trained + days, q, visits, env.get_state(),
                         agent_rng.bit_generator.state)


def is_valid_half_life(value: float) -> bool:
    """Half-life must be positive; ``inf`` (constant step size) is allowed."""
    return value > 0 and not math.isnan(value)
