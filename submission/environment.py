"""Implement the delivery grid using Gymnasium's Env API."""

from typing import Any

import gymnasium as gym

from rl_lab.contracts import MAP, ROWS, COLS, START, MOVES, REWARDS, STEP_REWARD, SLIP


class DeliveryEnv(gym.Env[int, int]):
    """One discrete state per grid cell and four movement actions."""

    def __init__(self, slip: float = SLIP) -> None:
        """Set up the Gymnasium spaces for the delivery maze.

        Args:
            slip: Probability that a move executes in a perpendicular direction.
        """
        if not 0 <= slip <= 1:
            raise ValueError("slip must be between 0 and 1.")
        self.slip = slip
        self.observation_space = gym.spaces.Discrete(ROWS * COLS)  # 35 cells
        self.action_space = gym.spaces.Discrete(4)                # Up, Right, Down, Left
        self.state = START

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Return (start observation, info) for a new episode.

        Args:
            seed: Gymnasium RNG seed for reproducible transitions. None keeps the current RNG.
            options: Optional reset settings from Gymnasium callers. This maze has none.
        """
        super().reset(seed=seed)  # seeds self.np_random
        self.state = START
        return self.state, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Return (next observation, reward, terminated, truncated, info).

        Args:
            action: Intended direction ID. Up=0, Right=1, Down=2, Left=3.

        The info fields describe the executed direction and the outcome.
        """
        #bt4of f3ln direction el 7asl (slip/wala l2)
        actual = action
        if self.np_random.random() < self.slip: #random no bet 0 to 1
            if self.np_random.random() < 0.5:
                actual = (action - 1) % 4   # perpendicular one way
            else:
                actual = (action + 1) % 4   # perpendicular other way
        #bt7wel move
        # return cells no to row w column
        row = self.state // COLS
        col = self.state % COLS
        new_row = row + MOVES[actual][0]
        new_col = col + MOVES[actual][1]
        #check the new row is between 0 and 4
        # the new column is between 0 and 6
        # the new cell is not a wall
        if new_row >= 0 and new_row < ROWS and new_col >= 0 and new_col < COLS and MAP[new_row][new_col] != "#":
            row = new_row
            col = new_col
        self.state = row * COLS + col
        #rewarding
        tile = MAP[row][col]
        if tile == "G":
            reward = REWARDS["G"]
            terminated = True
            outcome = "goal"
        elif tile == "X":
            reward = REWARDS["X"]
            terminated = True
            outcome = "hazard"
        else:
            reward = STEP_REWARD
            terminated = False
            outcome = None

        info = {"actual_action": actual, "outcome": outcome}
        return self.state, reward, terminated, False, info
