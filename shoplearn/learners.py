"""My three functions from Lab 07: value iteration's backup, Q-learning's choice and update.

The signatures are the ones the Lab 07 harness (``lab08_core``) calls.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead of value iteration: ``Q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] v[s2]``.

    Args:
        p_next: ``P[a, s, s2]``, shape ``(actions, states, states)``.
        reward: ``R[s, a]``, shape ``(states, actions)``.
        mask: True where the order fits on the shelf.
        v: Current value of every state.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``; orders that do not fit get ``-inf``.
    """
    future = np.einsum("ast,t->sa", p_next, v)
    q = reward + gamma * future
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties go to the smaller order (``argmax`` returns the first maximum).
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(legal[rng.integers(len(legal))])
    return int(np.argmax(np.where(mask[state], q[state], -np.inf)))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """``Q(s, a) += alpha * (r + gamma * max_a2 Q(s2, a2) - Q(s, a))``, in place.

    Always bootstraps from the next state: the end of a 100-day episode is truncation by the
    calendar, not a terminal state, so the future is not worth zero.
    """
    best_next = np.max(np.where(mask[next_state], q[next_state], -np.inf))
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
