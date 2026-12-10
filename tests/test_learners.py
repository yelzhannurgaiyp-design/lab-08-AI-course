"""My three Lab 07 functions, checked with the supplied checks and a few cases of my own."""

import numpy as np

from lab08_core import (ShopParams, check_bellman_backup, check_q_learning, legal_mask,
                        run_value_iteration)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_checks_pass():
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_backup_puts_minus_inf_on_orders_that_do_not_fit():
    from lab08_core import transition_model
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()
    assert np.isfinite(q[mask]).all()


def test_greedy_ties_go_to_the_smaller_order():
    mask = legal_mask(ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[0, 3] = q[0, 5] = 7.0
    assert epsilon_greedy(q, 0, 0.0, mask, np.random.default_rng(0)) == 3


def test_value_iteration_reaches_the_lab07_optimum():
    result = run_value_iteration(ShopParams(), 0.95, bellman_backup)
    assert round(result.score, 1) == 8460.2  # the optimum measured in Lab 07
