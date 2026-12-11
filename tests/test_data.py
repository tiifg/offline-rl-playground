from collections import Counter

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from offline_rl.data import (build_dataset, dataset_statistics, generate_trajectory,
                             load_dataset, optimal, returns_to_go, save_dataset)
from offline_rl.env import (BONUS_VALUES, COLLISION_COST, GOAL_REWARD, HORIZON,
                            STARTS, STEP_COST, TEST_STARTS, TRAIN_STARTS, VAL_STARTS, GridWorld)


def test_gym_api_and_collision():
    env = GridWorld()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=5)
    next_obs, reward, term, trunc, info = env.step(3)
    np.testing.assert_array_equal(obs[:2], next_obs[:2])
    assert next_obs[2] == pytest.approx(1 / HORIZON)
    assert reward == pytest.approx(STEP_COST + COLLISION_COST)
    assert info["collision"] and not term and not trunc


def test_bonus_once_and_goal():
    env = GridWorld()
    env.reset(options={"start": (0, 3)})
    obs, reward, _, _, info = env.step(1)
    assert info["collected"] and obs[3] == 1
    assert reward == pytest.approx(STEP_COST + BONUS_VALUES[0])
    env.step(3)
    obs, reward, _, _, info = env.step(1)
    assert obs[3] == 1 and not info["collected"] and reward == STEP_COST
    env.reset(options={"start": (3, 7)})
    _, reward, term, trunc, _ = env.step(1)
    assert term and not trunc and reward == pytest.approx(GOAL_REWARD + STEP_COST)
    with pytest.raises(RuntimeError):
        env.step(1)


def test_timeout_and_rtg():
    env = GridWorld()
    env.reset()
    for _ in range(HORIZON - 1):
        assert not env.step(3)[3]
    assert env.step(3)[2:4] == (False, True)
    np.testing.assert_array_equal(returns_to_go([2, -1, 5]), [6, 4, 5])


def test_expert_achieves_value():
    for seed in range(len(STARTS) * 2):
        ep = generate_trajectory("expert", seed)
        y, x = np.rint(ep["observations"][0, :2] * [6, 8]).astype(int)
        assert ep["returns_to_go"][0] == pytest.approx(optimal(y, x, 0, HORIZON)[0])
        assert ep["terminated"][-1]
    assert optimal(3, 7, 0, 1)[0] == pytest.approx(7.85)


def test_fixed_split_round_trip(tmp_path):
    dataset = build_dataset("Mixed", 42, 1024, 512)
    train, val = dataset["train"], dataset["val"]
    assert {ep["episode_id"] for ep in train}.isdisjoint(ep["episode_id"] for ep in val)
    assert {ep["rollout_seed"] for ep in train}.isdisjoint(ep["rollout_seed"] for ep in val)
    assert set(TRAIN_STARTS).isdisjoint(VAL_STARTS + TEST_STARTS)
    assert set(VAL_STARTS).isdisjoint(TEST_STARTS)
    train_starts = {tuple(ep["observations"][0, :2]) for ep in train}
    assert train_starts.isdisjoint(tuple(ep["observations"][0, :2]) for ep in val)
    for split, budget in (("train", 1024), ("val", 512)):
        totals = Counter()
        for ep in dataset[split]:
            totals[ep["policy"]] += len(ep["actions"])
            assert (ep["terminated"] | ep["truncated"]).sum() == 1
        assert list(totals.values()) == [budget // 4] * 4
    path = tmp_path / "data.npz"
    save_dataset(path, dataset)
    for split, episodes in load_dataset(path).items():
        assert dataset_statistics(episodes) == dataset_statistics(dataset[split])


def test_reference_routes_reach_goal_with_distinct_returns():
    from offline_rl.data import reference_routes
    from offline_rl.env import GOAL

    quick, long, bonus = reference_routes().values()
    assert all(route["positions"][-1] == GOAL for route in (quick, long, bonus))
    assert len(quick["rewards"]) < len(long["rewards"])
    assert sum(bonus["rewards"]) > sum(long["rewards"]) > sum(quick["rewards"])
