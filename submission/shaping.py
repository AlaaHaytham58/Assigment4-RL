"""Choose parameters for the six two-goal reward-shaping scenarios."""

from rl_lab.shaping import Parameters


def near_risky() -> Parameters:
    """Choose the near goal by the cliff-edge route."""
    return {"slip": 0.0, "gamma": 0.5, "step_reward": -1.0}


def near_safe() -> Parameters:
    """Choose the near goal by the upper route."""
    return {"slip": 0.3, "gamma": 0.5, "step_reward": -1.0}


def far_risky() -> Parameters:
    """Choose the far goal by the cliff-edge route."""
    return {"slip": 0.0, "gamma": 0.9, "step_reward": -1.0}


def far_safe() -> Parameters:
    """Choose the far goal by the upper route."""
    return {"slip": 0.05, "gamma": 0.9, "step_reward": 0.5}


def avoid_all_exits() -> Parameters:
    """Stay in a cycle without entering a terminal cell."""
    return {"slip": 0.0, "gamma": 0.95, "step_reward": 1.0}


def rush_to_exit() -> Parameters:
    """Step into the nearest terminal cell immediately."""
    return {"slip": 0.0, "gamma": 0.9, "step_reward": -10.0}