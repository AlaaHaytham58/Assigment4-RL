"""Implement Bellman action values, a synchronous sweep, and value iteration."""

from collections.abc import Sequence

from rl_lab.model import FiniteModel


def action_values(model: FiniteModel, values: Sequence[float], state: int, gamma: float) -> tuple[float, ...]:
    result = []
    for action in model.actions:
        total = 0.0
        for probability, next_state, reward, terminated in model.transitions(state, action):
            future = 0.0 if terminated else gamma * values[next_state]
            total += probability * (reward + future)
        result.append(total)
    return tuple(result)


def value_iteration_sweep(model: FiniteModel, values: Sequence[float], gamma: float
                          ) -> tuple[list[float], list[int | None], float]:
    new_values = [0.0] * len(values)
    policy = [None] * len(values)
    max_delta = 0.0
    for state in range(len(values)):
        if model.is_terminal(state):
            continue
        q = action_values(model, values, state, gamma)
        best = max(q)
        new_values[state] = best
        policy[state] = q.index(best)
        max_delta = max(max_delta, abs(best - values[state]))
    return new_values, policy, max_delta


def value_iteration(model: FiniteModel, *, gamma: float, max_iterations: int = 200,
                    tolerance: float = 1e-6) -> tuple[list[float], list[int | None], int]:
    values = [0.0] * len(model.states)
    policy = [None] * len(model.states)
    sweeps = 0
    while sweeps < max_iterations:
        values, policy, max_delta = value_iteration_sweep(model, values, gamma)
        sweeps += 1
        if max_delta <= tolerance:
            break
    return values, policy, sweeps
