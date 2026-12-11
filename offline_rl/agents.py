"""Common rollout interface for trained and future offline agents."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from .data import optimal
from .env import COLS, HORIZON, MOVES, ROWS, GridWorld
from .models import BehaviorCloning, DecisionTransformer


@dataclass
class History:
    observations: list
    actions: list
    remaining_returns: list


@dataclass
class Decision:
    action: int
    probabilities: np.ndarray | None = None
    attention: np.ndarray | None = None
    token_labels: tuple = ()


class Agent(Protocol):
    def act(self, history: History, rng: np.random.Generator, *, attention: bool = False) -> Decision:
        """Choose the action for the last observation in history."""
        ...


class RandomAgent:
    def act(self, history, rng, *, attention=False):
        return Decision(int(rng.integers(len(MOVES))), np.full(len(MOVES), 1 / len(MOVES)))


class OracleAgent:
    def act(self, history, rng, *, attention=False):
        y, x, mask, remaining = planner_state(history.observations[-1])
        _, action = optimal(y, x, mask, remaining)
        return Decision(action, np.eye(len(MOVES))[action])


def planner_state(observation):
    y, x, step = np.rint(observation[:3] * [ROWS - 1, COLS - 1, HORIZON]).astype(int)
    mask = sum(int(bit) << i for i, bit in enumerate(observation[3:]))
    return int(y), int(x), mask, HORIZON - int(step)


class TorchAgent:
    def __init__(self, model, context, rtg_scale, device):
        self.model = model.to(device).eval()
        self.context = context
        self.rtg_scale = rtg_scale
        self.device = device

    @torch.inference_mode()
    def act(self, history, rng, *, attention=False):
        end = len(history.observations)
        start = max(0, end - self.context)
        tensor = lambda items, dtype: torch.as_tensor(np.asarray(items), dtype=dtype,
                                                      device=self.device).unsqueeze(0)
        observations = tensor(history.observations[start:], torch.float32)
        actions = tensor([*history.actions[start:], 0], torch.long)
        rtg = tensor(history.remaining_returns[start:], torch.float32) / self.rtg_scale
        times = tensor(range(start, end), torch.long)
        mask = torch.ones_like(times, dtype=torch.bool)
        logits, weights = self.model(observations, actions, rtg, times, mask, attention=attention, right_padded=True)
        probs = logits[0, -1].softmax(-1).cpu().numpy()
        token_labels = ()
        layer_attention = None
        if weights:
            layer_attention = torch.stack([value[0] for value in weights]).cpu().numpy()
            token_labels = tuple(f"{name}{t}" for t in range(start, end)
                                 for name in self.model.token_names)
            # The last action slot is a placeholder for the action being selected.
            layer_attention = layer_attention[..., :-1, :-1]
            token_labels = token_labels[:-1]
        return Decision(int(probs.argmax()), probs, layer_attention, token_labels)


def make_model(kind, parameters):
    if kind == "BC":
        return BehaviorCloning(width=parameters["bc_width"], grid_encoding=parameters.get("grid_encoding", False))
    if kind in {"DT", "DT-no-RTG", "DT-shuffled-RTG"}:
        return DecisionTransformer(width=parameters["width"], heads=parameters["heads"],
                                   layers=parameters["layers"], dropout=parameters["dropout"],
                                   use_rtg=kind != "DT-no-RTG",
                                   grid_encoding=parameters.get("grid_encoding", False),
                                   smooth_time=parameters.get("smooth_time", False),
                                   rtg_basis=parameters.get("rtg_basis", False))
    raise ValueError(f"Unknown model: {kind}")


def load_agent(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    spec = checkpoint["spec"]
    model = make_model(spec["kind"], spec["parameters"])
    model.load_state_dict(checkpoint["model"])
    return TorchAgent(model, spec["context"], spec["parameters"]["rtg_scale"], device)


def rollout(agent: Agent, target, seed, *, start=None, capture_attention=False):
    """The evaluation environment is isolated from the frozen training buffers."""
    env = GridWorld()
    options = {"random_start": True} if start is None else {"start": start}
    obs, info = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9541]))
    history = History([obs], [], [float(target)])
    positions = [info["position"]]
    decisions, rewards, collisions, bonuses = [], [], [], []
    while True:
        decision = agent.act(history, rng, attention=capture_attention)
        obs, reward, terminated, truncated, info = env.step(decision.action)
        decisions.append(decision)
        rewards.append(reward)
        collisions.append(info["collision"])
        bonuses.append(info["collected"])
        positions.append(info["position"])
        history.actions.append(decision.action)
        history.observations.append(obs)
        history.remaining_returns.append(history.remaining_returns[-1] - reward)
        if terminated or truncated:
            break
    return {"positions": positions, "rewards": rewards, "remaining_rtg": history.remaining_returns,
            "decisions": decisions, "collisions": collisions, "bonuses": bonuses,
            "terminated": terminated, "truncated": truncated}
