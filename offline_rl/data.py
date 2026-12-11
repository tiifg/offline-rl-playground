"""Generate and freeze complete offline trajectories before optimization."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .env import (BONUSES, BONUS_VALUES, GOAL, HORIZON, MOVES, STARTS,
                  TRAIN_STARTS, VAL_STARTS, GridWorld, transition, valid)

POLICIES = ("random", "noisy", "medium", "expert")
DATASETS = {"Random": ("random",), "Medium": ("medium",), "Expert": ("expert",),
            "Mixed": POLICIES}
FIELDS = ("observations", "actions", "rewards", "terminated", "truncated",
          "timesteps", "returns_to_go")


@lru_cache(maxsize=None)
def optimal(y, x, mask, remaining, bonuses=True):
    """Exact finite-horizon Bellman recursion, with deterministic tie breaking."""
    if remaining == 0 or (y, x) == GOAL:
        return 0.0, 0
    values = []
    for action in range(len(MOVES)):
        ny, nx, next_mask, reward, _, _, collected = transition(y, x, mask, action)
        if collected and not bonuses:
            reward -= BONUS_VALUES[BONUSES.index((ny, nx))]
        values.append(reward + optimal(ny, nx, next_mask, remaining - 1, bonuses)[0])
    action = max(range(len(MOVES)), key=values.__getitem__)
    return values[action], action


def returns_to_go(rewards):
    return np.cumsum(np.asarray(rewards, dtype=np.float64)[::-1])[::-1].astype(np.float32)


def generate_trajectory(policy, seed, episode_id="sample", starts=STARTS, *, action_fn=None):
    env = GridWorld()
    start_rng, rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    start = starts[int(start_rng.integers(len(starts)))]
    obs, _ = env.reset(seed=int(seed), options={"start": start})
    record = {field: [] for field in FIELDS[:5]}
    while True:
        explore = policy == "random" or (policy == "noisy" and rng.random() < 0.28)
        if action_fn is not None:
            action = action_fn(env)
        elif explore:
            action = int(rng.integers(len(MOVES)))
        else:
            action = optimal(env.y, env.x, env.mask, HORIZON - env.steps, policy != "medium")[1]
        next_obs, reward, terminated, truncated, _ = env.step(action)
        for field, value in zip(FIELDS, (obs, action, reward, terminated, truncated)):
            record[field].append(value)
        obs = next_obs
        if terminated or truncated:
            break
    types = (np.float32, np.int64, np.float32, bool, bool)
    episode = {key: np.asarray(record[key], dtype=dtype) for key, dtype in zip(FIELDS, types)}
    episode["timesteps"] = np.arange(len(episode["actions"]), dtype=np.int64)
    episode["returns_to_go"] = returns_to_go(episode["rewards"])
    return dict(episode, episode_id=episode_id, policy=policy, rollout_seed=int(seed))


def _fixed_budget(policy, budget, rng, prefix, starts, *, sampler=None):
    """Select whole episodes whose lengths sum exactly to the quota.

    Keep a bounded tail for subset-sum selection. This limits selection bias
    and avoids storing a prefix search table proportional to the full budget.
    """
    prefix_episodes = []
    index = 0

    def sample():
        nonlocal index
        seed = int(rng.integers(0, 2**63 - 1))
        episode_id = f"{prefix}/{index}"
        episode = (generate_trajectory(policy, seed, episode_id, starts) if sampler is None
                   else sampler(policy, seed, episode_id, starts, index))
        index += 1
        return episode

    while budget > 8 * HORIZON:
        episode = sample()
        prefix_episodes.append(episode)
        budget -= len(episode["actions"])

    # Each predecessor points into a snapshot from before the current episode.
    paths = {0: ()}
    for _ in range(5000):
        episode = sample()
        length = len(episode["actions"])
        for subtotal, path in list(paths.items()):
            total = subtotal + length
            if total <= budget and total not in paths:
                paths[total] = (*path, episode)
        if budget in paths:
            return prefix_episodes + list(paths[budget])
    raise ValueError(f"Could not realize a whole-episode quota of {budget} for {policy}")


def build_dataset(name, seed, train_budget, val_budget):
    policies = DATASETS[name]
    streams = np.random.SeedSequence([seed, list(DATASETS).index(name)]).spawn(2 * len(policies))
    result = {}
    for split_index, (split, budget) in enumerate((("train", train_budget), ("val", val_budget))):
        if budget < len(policies) * 4 * HORIZON or budget % (len(policies) * HORIZON):
            raise ValueError("Budget must be a multiple of horizon × policy count with ≥4 horizons per policy")
        result[split] = []
        for i, policy in enumerate(policies):
            rng = np.random.default_rng(streams[split_index * len(policies) + i])
            result[split].extend(_fixed_budget(policy, budget // len(policies), rng,
                                               f"{seed}/{name}/{split}/{policy}",
                                               TRAIN_STARTS if split == "train" else VAL_STARTS))
    return result


def save_dataset(path, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split, episodes in dataset.items():
        arrays[f"{split}__offsets"] = np.cumsum([0, *(len(ep["actions"]) for ep in episodes)])
        for field in FIELDS:
            arrays[f"{split}__{field}"] = np.concatenate([ep[field] for ep in episodes])
        for field in ("policy", "episode_id", "rollout_seed"):
            arrays[f"{split}__{field}"] = np.asarray([ep[field] for ep in episodes])
    np.savez_compressed(path, **arrays)


def load_dataset(path):
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        for split in ("train", "val"):
            offsets = arrays[f"{split}__offsets"]
            fields = {field: arrays[f"{split}__{field}"] for field in FIELDS}
            meta = {field: arrays[f"{split}__{field}"] for field in ("policy", "episode_id", "rollout_seed")}
            result[split] = []
            for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
                episode = {field: values[start:end] for field, values in fields.items()}
                episode.update({field: values[index].item() for field, values in meta.items()})
                result[split].append(episode)
    return result


def dataset_statistics(episodes):
    actions = np.concatenate([ep["actions"] for ep in episodes])
    states = np.concatenate([ep["observations"] for ep in episodes])
    return {
        "episodes": len(episodes), "transitions": len(actions),
        "unique_trajectories": len({tuple(ep[field].tobytes() for field in FIELDS) for ep in episodes}),
        "unique_state_actions": len(np.unique(np.column_stack((states, actions)), axis=0)),
        "initial_states": len(np.unique(np.stack([ep["observations"][0] for ep in episodes]), axis=0)),
        "extra_actions_at_same_state": (len(np.unique(np.column_stack((states, actions)), axis=0))
                                        - len(np.unique(states, axis=0))),
        "returns": [float(ep["returns_to_go"][0]) for ep in episodes],
        "lengths": [len(ep["actions"]) for ep in episodes],
        "unique_markov_states": len(np.unique(states, axis=0)),
        "unique_position_bonus_states": len(np.unique(states[:, [0, 1, 3, 4, 5]], axis=0)),
        "unique_positions": len(np.unique(states[:, :2], axis=0)),
        "action_counts": np.bincount(actions, minlength=len(MOVES)).tolist(),
        "composition": {
            policy: {"episodes": sum(ep["policy"] == policy for ep in episodes),
                     "transitions": sum(len(ep["actions"]) for ep in episodes if ep["policy"] == policy)}
            for policy in dict.fromkeys((*POLICIES, *(ep["policy"] for ep in episodes)))
        },
    }


def reference_routes():
    """Three deterministic demonstrations from the standard start."""
    from collections import deque

    def shortest(start, end):
        queue = deque([(start, ())])
        visited = {start}
        while queue:
            (y, x), route = queue.popleft()
            if (y, x) == end:
                return route
            for action, (dy, dx) in enumerate(MOVES):
                next_pos = (y + dy, x + dx)
                if valid(*next_pos) and next_pos not in visited:
                    queue.append((next_pos, (*route, action)))
                    visited.add(next_pos)
        raise ValueError(f"No route from {start} to {end}")

    env = GridWorld()
    routes = {}
    for kind in ("Короткий", "Длинный", "С бонусами"):
        _, info = env.reset()
        positions = [info["position"]]
        start = positions[0]
        if kind == "Короткий":
            planned = iter(shortest(start, GOAL))
        if kind == "Длинный":
            waypoints = (start, (6, 0), (6, 8), (6, 7), (3, 7), GOAL)
            planned = iter(action for a, b in zip(waypoints, waypoints[1:]) for action in shortest(a, b))
        rewards = []
        while True:
            action = (optimal(env.y, env.x, env.mask, HORIZON - env.steps)[1]
                      if kind == "С бонусами" else next(planned))
            _, reward, end, truncated, info = env.step(action)
            positions.append(info["position"])
            rewards.append(reward)
            if end or truncated:
                break
        routes[kind] = {"positions": positions, "rewards": rewards}
    return routes
