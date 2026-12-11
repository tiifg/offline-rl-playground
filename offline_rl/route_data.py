"""Fixed offline route strata and a frozen confirmation split."""

from collections import defaultdict, deque
from functools import lru_cache

import numpy as np

from .data import _fixed_budget, generate_trajectory
from .env import (BONUSES, BONUS_VALUES, COLS, GOAL, GOAL_REWARD, HORIZON, MOVES,
                  ROWS, STEP_COST, TEST_STARTS, TRAIN_STARTS, VAL_STARTS, transition, valid)

ROUTE_POLICIES = ("route_low", "route_mid", "route_high")
CONFIRM_STARTS = ((0, 3), (0, 5), (1, 3), (2, 3), (2, 4), (3, 3), (6, 3), (6, 4))
ROUTE_START_GROUPS = {"ID": TRAIN_STARTS, "validation": VAL_STARTS,
                      "OOD": CONFIRM_STARTS, "legacy_OOD": TEST_STARTS}


@lru_cache(maxsize=1)
def _reverse_edges():
    incoming = defaultdict(list)
    for y in range(ROWS):
        for x in range(COLS):
            if not valid(y, x) or (y, x) == GOAL:
                continue
            for mask in range(1 << len(BONUSES)):
                for action in range(len(MOVES)):
                    ny, nx, next_mask, _, _, collision, _ = transition(y, x, mask, action)
                    if not collision:
                        incoming[ny, nx, next_mask].append((y, x, mask))
    return incoming


@lru_cache(maxsize=None)
def _distances(mask):
    goal = (*GOAL, mask)
    distances = {goal: 0}
    queue = deque([goal])
    incoming = _reverse_edges()
    while queue:
        node = queue.popleft()
        for state in incoming[node]:
            if state not in distances:
                distances[state] = distances[node] + 1
                queue.append(state)
    return distances


@lru_cache(maxsize=None)
def route_targets(start):
    """Choose feasible zero-, one- and three-bonus goals by exact route reward."""
    targets = {}
    for tier, count in zip(("low", "mid", "high"), (0, 1, len(BONUSES))):
        candidates = []
        for mask in range(1 << len(BONUSES)):
            if mask.bit_count() != count:
                continue
            distance = _distances(mask).get((*start, 0), HORIZON + 1)
            if distance <= HORIZON:
                value = GOAL_REWARD + distance * STEP_COST + sum(
                    v for i, v in enumerate(BONUS_VALUES) if mask & (1 << i)
                )
                candidates.append((value, mask))
        targets[tier] = max(candidates)
    return targets


def route_actions(start, tier, rng):
    _, mask = route_targets(start)[tier]
    distances = _distances(mask)
    state = (*start, 0)
    while state[:2] != GOAL:
        choices = []
        for action in range(len(MOVES)):
            successor = transition(*state, action)[:3]
            if distances.get(successor) == distances[state] - 1:
                choices.append((action, successor))
        index = int(rng.integers(len(choices))) if len(choices) > 1 and rng.random() < .15 else 0
        action, state = choices[index]
        yield action


def _sample_route(policy, seed, episode_id, starts, index=0):
    start = starts[index % len(starts)]
    if policy not in ROUTE_POLICIES:
        return generate_trajectory(policy, seed, episode_id, (start,))
    rng = np.random.default_rng(seed)
    actions = route_actions(start, policy.removeprefix("route_"), rng)
    return generate_trajectory(policy, seed, episode_id, (start,), action_fn=lambda _: next(actions))


def build_route_dataset(name, seed, train_budget, val_budget):
    if name != "Mixed":
        from .data import build_dataset
        return build_dataset(name, seed, train_budget, val_budget)
    weights = (9, 9, 10, 4)
    policies = (*ROUTE_POLICIES, "noisy")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 794]))
    result = {}
    for split, budget, starts in (("train", train_budget, TRAIN_STARTS), ("val", val_budget, VAL_STARTS)):
        if budget % sum(weights):
            raise ValueError("Route budgets must be divisible by 32")
        result[split] = []
        for policy, weight in zip(policies, weights):
            ordered = tuple(starts[i] for i in rng.permutation(len(starts)))
            result[split].extend(_fixed_budget(policy, budget * weight // sum(weights), rng,
                f"{seed}/{name}/{split}/{policy}", ordered, sampler=_sample_route))
    return result


def start_rtg_statistics(episodes):
    grouped = defaultdict(list)
    for ep in episodes:
        start = tuple(np.rint(ep["observations"][0, :2] * [ROWS - 1, COLS - 1]).astype(int).tolist())
        grouped[start].append((float(ep["returns_to_go"][0]), ep["policy"], int(ep["actions"][0]),
                               bool(ep["terminated"][-1])))
    result = []
    for (y, x), records in sorted(grouped.items()):
        for value, policy, action, success in sorted(set(records)):
            result.append(dict(start_y=y, start_x=x, target=value, policy=policy,
                               first_action=action, success=success,
                               episodes=records.count((value, policy, action, success))))
    return result
