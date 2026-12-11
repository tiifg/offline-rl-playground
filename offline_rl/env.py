"""Deterministic GridWorld dynamics shared by Gymnasium and the planner."""

from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ROWS = 7
COLS = 9
HORIZON = 32
START = (3, 0)
GOAL = (3, 8)
WALLS = frozenset({(1, 2), (2, 2), (3, 2), (4, 2), (5, 2),
                   (1, 6), (2, 6), (4, 6), (5, 6), (4, 4), (5, 4)})
BONUSES = ((0, 4), (6, 5), (1, 7))
BONUS_VALUES = (4.0, 5.0, 3.0)
TRAIN_STARTS = (START, (0, 0), (4, 1), (5, 1), (2, 1))
VAL_STARTS = ((2, 0), (6, 2), (0, 1))
TEST_STARTS = ((0, 2), (1, 0), (1, 1), (3, 1), (4, 0), (5, 0), (6, 0), (6, 1))
STARTS = TRAIN_STARTS + VAL_STARTS + TEST_STARTS
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTIONS = ("Вверх", "Вправо", "Вниз", "Влево")
OBS_DIM = 3 + len(BONUSES)
STEP_COST = -0.15
COLLISION_COST = -0.45
GOAL_REWARD = 8.0


def valid(y, x):
    return 0 <= y < ROWS and 0 <= x < COLS and (y, x) not in WALLS


@lru_cache(maxsize=None)
def transition(y, x, mask, action):
    dy, dx = MOVES[action]
    ny, nx = y + dy, x + dx
    collision = not valid(ny, nx)
    if collision:
        ny, nx = y, x
    reward = STEP_COST + COLLISION_COST * collision
    bonus = (ny, nx) in BONUSES and not collision
    collected = False
    if bonus:
        index = BONUSES.index((ny, nx))
        if not (mask & (1 << index)):
            mask |= 1 << index
            reward += BONUS_VALUES[index]
            collected = True
    at_goal = (ny, nx) == GOAL
    return ny, nx, mask, reward + GOAL_REWARD * at_goal, at_goal, collision, collected


class GridWorld(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 5}

    def __init__(self, render_mode=None):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unknown render mode {render_mode!r}")
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(len(MOVES))
        self.observation_space = spaces.Box(0, 1, shape=(OBS_DIM,), dtype=np.float32)
        self.finished = True

    def _observation(self):
        return np.array([self.y / (ROWS - 1), self.x / (COLS - 1),
                         self.steps / HORIZON,
                         *(bool(self.mask & (1 << i)) for i in range(len(BONUSES)))],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        default = STARTS[int(self.np_random.integers(len(STARTS)))] if options.get("random_start") else START
        self.y, self.x = options.get("start", default)
        if not valid(self.y, self.x) or (self.y, self.x) == GOAL:
            raise ValueError("Start must be a traversable non-goal cell")
        self.mask = self.steps = 0
        self.finished = False
        return self._observation(), {"position": (self.y, self.x)}

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset before stepping a finished episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.y, self.x, self.mask, reward, terminated, collision, collected = transition(
            self.y, self.x, self.mask, int(action)
        )
        self.steps += 1
        truncated = self.steps >= HORIZON and not terminated
        self.finished = terminated or truncated
        return self._observation(), reward, terminated, truncated, {
            "position": (self.y, self.x), "collision": collision, "collected": collected
        }

    def render(self):
        if self.render_mode != "rgb_array" or not hasattr(self, "mask"):
            return None
        grid = np.empty((ROWS, COLS, 3), dtype=np.uint8)
        grid[:] = (29, 42, 59)
        for pos in WALLS:
            grid[pos] = (87, 102, 125)
        for index, pos in enumerate(BONUSES):
            if not self.mask & (1 << index):
                grid[pos] = (255, 190, 94)
        grid[GOAL] = (108, 225, 166)
        grid[self.y, self.x] = (88, 215, 255)
        return np.repeat(np.repeat(grid, 32, axis=0), 32, axis=1)
