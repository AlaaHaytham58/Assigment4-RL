"""Implement action selection and the two scalar tabular updates."""

import numpy as np
from numpy.typing import ArrayLike


def choose_action(values: ArrayLike, epsilon: float, rng: np.random.Generator) -> int:
    """Return an action index from one row of action values.

    Args:
        values: Q-values for one state, indexed by action ID.
        epsilon: Probability of choosing an action through exploration.
        rng: Supplied random generator for exploration and greedy ties.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)

    # Explore
    if rng.random() < epsilon:
        return int(rng.integers(n)) #law 3ltool pick awal option robot prefere up 3ltool law everyhting is 0 unfaitr bais

    # Exploit->PICK ACTION WITH HEIGHEST Q VALUE
    best = values.max()
    best_actions = []
    for a in range(n):
        if values[a] == best:
            best_actions.append(a)
    return int(best_actions[rng.integers(len(best_actions))])


def q_learning_update(current: float, reward: float, next_values: ArrayLike, *, alpha: float,
                      gamma: float, terminated: bool) -> float:
    """Return the updated Q-learning value as a scalar.

    Args:
        current: Q-value of the state-action pair before the transition.
        reward: Immediate reward from the environment.
        next_values: Q-values at the successor state, indexed by action ID.
        alpha: Learning rate for the update.
        gamma: Discount factor for future rewards.
        terminated: Whether the transition reached a true terminal state.
    """
    if terminated:
        target = reward
    else:
        target = reward + gamma * float(np.max(next_values))   # best next action
    return float(current + alpha * (target - current))


def sarsa_update(current: float, reward: float, next_values: ArrayLike, next_action: int | None, *,
                 alpha: float, gamma: float, terminated: bool) -> float:
    """Return the updated SARSA value as a scalar.

    Args:
        current: Q-value of the state-action pair before the transition.
        reward: Immediate reward from the environment.
        next_values: Q-values at the successor state, indexed by action ID.
        next_action: Action already chosen at the successor state. None on termination.
        alpha: Learning rate for the update.
        gamma: Discount factor for future rewards.
        terminated: Whether the transition reached a true terminal state.
    """
    if terminated:
        target = reward
    else:
        target = reward + gamma * float(next_values[next_action])   # the action we will really take
    return float(current + alpha * (target - current))
