import json

import numpy as np
import pytest
import torch

from offline_rl.agents import load_agent
from offline_rl.data import optimal
from offline_rl.env import HORIZON, TEST_STARTS, TRAIN_STARTS, VAL_STARTS
from offline_rl.experiments import read_config, run
from offline_rl.models import DecisionTransformer
from offline_rl.presentation import complete_run
from offline_rl.route_data import CONFIRM_STARTS, build_route_dataset, route_targets, start_rtg_statistics
from offline_rl.train import fit


def test_route_data_balanced_and_disjoint():
    assert set(CONFIRM_STARTS).isdisjoint(TRAIN_STARTS + VAL_STARTS + TEST_STARTS)
    dataset = build_route_dataset("Mixed", 11, 3072, 768)
    assert [sum(len(ep["rewards"]) for ep in eps) for eps in dataset.values()] == [3072, 768]
    for split, starts in (("train", TRAIN_STARTS), ("val", VAL_STARTS)):
        support = start_rtg_statistics(dataset[split])
        for start in starts:
            local = [r for r in support if (r["start_y"], r["start_x"]) == start]
            for tier, (target, _) in route_targets(start).items():
                assert any(r["policy"] == f"route_{tier}" and r["success"]
                           and r["target"] == pytest.approx(target, abs=1e-5) for r in local)
    for start in CONFIRM_STARTS:
        values = [value for value, _ in route_targets(start).values()]
        assert values[0] < values[1] < values[2]
        assert values[2] == pytest.approx(optimal(*start, 0, HORIZON)[0])


def test_lifted_tokens_have_no_leakage():
    model = DecisionTransformer(dropout=0., grid_encoding=True, smooth_time=True, rtg_basis=True).eval()
    x = torch.rand(1, 5, 6)
    actions = torch.tensor([[2, 1, 0, 3, 0]])
    targets = torch.tensor([[.3, .4, .5, .6, .7]])
    t = torch.arange(5)[None]
    valid = torch.tensor([[True, True, True, True, False]])
    a, mask = model(x, actions, targets, t, valid, attention=True)
    b, _ = model(x, actions, targets, t, valid, right_padded=True)
    torch.testing.assert_close(a[valid], b[valid])
    actions[:, 2:] = (actions[:, 2:] + 1) % 4
    x[:, 3:] = 0
    targets[:, 3:] += 1
    c, _ = model(x, actions, targets, t, valid, right_padded=True)
    torch.testing.assert_close(a[:, :3], c[:, :3])
    for layer in mask:
        assert layer[..., -3:].count_nonzero() == 0


def test_epoch_resume_is_bitwise_reproducible(tmp_path, monkeypatch):
    cfg = read_config("configs/final.json")
    params = cfg["training"] | dict(width=12, layers=1, heads=3, epochs=3, batch_size=128)
    spec = dict(kind="DT", context=3, loss_mode="last", parameters=params, seed=11)
    data = build_route_dataset("Expert", 11, 256, 128)
    uninterrupted = fit(data, spec, "cpu")
    partial = tmp_path / "resume.pt"
    write = torch.save

    def stop_after_epoch_one(state, destination):
        if len(state["history"]) == 2:
            raise InterruptedError("simulated interruption")
        return write(state, destination)

    with monkeypatch.context() as m:
        m.setattr(torch, "save", stop_after_epoch_one)
        with pytest.raises(InterruptedError):
            fit(data, spec, "cpu", resume_path=partial, signature={"schema":4})
    restored = fit(data, spec, "cpu", resume_path=partial, signature={"schema":4})
    assert uninterrupted["history"] == restored["history"]
    for key in uninterrupted["model"]:
        torch.testing.assert_close(uninterrupted["model"][key], restored["model"][key], atol=0, rtol=0)


def test_completed_bundle_validation_and_load(tmp_path, monkeypatch):
    cfg = read_config("configs/final.json")
    cfg.update(seeds=[11], datasets=["Expert"], train_transitions=256, val_transitions=128,
               main_context=1, contexts=[1], target_quantiles=[], rtg_shuffle=False)
    cfg["training"].update(epochs=1, width=12, layers=1)
    cfg["bc_training"]["epochs"] = 1
    result = run(cfg, tmp_path, "cpu")
    assert complete_run(result, cfg)
    catalog = json.loads((result / "catalog.json").read_text())
    for row in catalog:
        assert load_agent(result / row["file"]).context == row["context"]
    path = result / catalog[0]["file"]
    ck = torch.load(path, weights_only=True)
    ck["signature"]["schema"] = -1
    torch.save(ck, path)
    assert not complete_run(result, cfg)
