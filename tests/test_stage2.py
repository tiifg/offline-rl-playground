import numpy as np
import pytest
import torch

from offline_rl.agents import History, OracleAgent, TorchAgent, rollout
from offline_rl.data import generate_trajectory, optimal
from offline_rl.env import HORIZON, STARTS
from offline_rl.experiments import rtg_category, sweep_settings
from offline_rl.models import DecisionTransformer
from offline_rl.train import Windows, _positions, permuted_returns, seed_everything


def test_oracle_and_target_ranges():
    for start in STARTS:
        ep = rollout(OracleAgent(), 999, 13, start=start)
        oracle = optimal(*start, 0, HORIZON)[0]
        assert ep["terminated"] and not any(ep["collisions"])
        assert sum(ep["rewards"]) == pytest.approx(oracle)
    assert rtg_category(5, 6, 8, 10) == "outside_train_attainable"
    assert rtg_category(9, 6, 8, 10) == "outside_train_attainable"
    assert rtg_category(7, 6, 8, 10) == "within_train"
    assert rtg_category(11, 6, 12, 10) == "above_oracle"
    assert "above_train_attainable" not in sweep_settings({}, 6, 8, 8, 6)
    assert sweep_settings({}, 6, 8, 10, 6)["above_train_attainable"] == 9


def test_fit_inference_inputs_and_fast_attention_match():
    seed_everything(11)
    ep = generate_trajectory("expert", 11)
    model = DecisionTransformer(dropout=0.)
    model.eval()
    agent = TorchAgent(model, 12, 10., "cpu")
    current = 14
    obs = ep["observations"][:current + 1]
    actions = ep["actions"][:current]
    rtg = float(ep["returns_to_go"][0]) - np.r_[0, np.cumsum(ep["rewards"][:current], dtype=np.float64)]
    history = History(list(obs), list(actions), list(rtg))
    seen = []
    handle = model.register_forward_pre_hook(lambda module, args: seen.extend(args))
    decision = agent.act(history, np.random.default_rng(11))
    handle.remove()
    window = Windows([ep], 12, 10.)[current]
    for i, (actual, expected) in enumerate(zip(seen, window)):
        if i == 1:  # Current action is intentionally a placeholder.
            actual, expected = actual[..., :-1], expected[..., :-1]
        torch.testing.assert_close(actual[0], expected)
    captured = agent.act(history, np.random.default_rng(11), attention=True)
    np.testing.assert_allclose(decision.probabilities, captured.probabilities, atol=1e-6)
    padded = [v.unsqueeze(0) for v in Windows([ep], 12, 10.)[1]]
    slow, _ = model(*padded, attention=True)
    fast, _ = model(*padded, right_padded=True)
    torch.testing.assert_close(slow[padded[-1]], fast[padded[-1]])


def test_last_selection_and_shuffle():
    ep = generate_trajectory("expert", 11)
    shuffled, = permuted_returns([ep], 44)
    np.testing.assert_array_equal(np.sort(shuffled), np.sort(ep["returns_to_go"]))
    assert not np.array_equal(shuffled, ep["returns_to_go"])
    states, actions, rtg, times, mask = Windows([ep], 6, 10.).tensors
    logits = torch.randn((*actions.shape, 4))
    _, last = _positions(logits, actions, mask, "last")
    np.testing.assert_array_equal(last, ep["actions"])


def test_early_stopping_uses_held_out_loss_and_keeps_best_weights():
    from offline_rl.train import fit

    train, val = [generate_trajectory("expert", seed, starts=(start,))
                  for seed, start in zip((11, 42), STARTS)]
    params = dict(threads=2, epochs=8, batch_size=32, learning_rate=0., weight_decay=0.,
                  rtg_scale=10., bc_width=12, patience=2, min_delta=.001)
    spec = dict(kind="BC", context=1, loss_mode="last", seed=11, parameters=params)
    result = fit(dict(train=[train], val=[val]), spec, "cpu")
    assert result["best_epoch"] == 1
    assert len(result["history"]) == 3
    assert result["history"][0]["val_loss"] == result["history"][-1]["val_loss"]
