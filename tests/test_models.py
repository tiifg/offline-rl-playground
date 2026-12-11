import numpy as np
import pytest
import torch

from offline_rl.agents import RandomAgent, rollout
from offline_rl.env import OBS_DIM
from offline_rl.models import DecisionTransformer
from offline_rl.train import masked_loss, seed_everything


def batch():
    torch.manual_seed(19)
    return [torch.randn(1, 5, OBS_DIM), torch.tensor([[0, 1, 2, 3, 0]]),
            torch.randn(1, 5), torch.arange(5)[None], torch.ones((1, 5), dtype=torch.bool)]


@pytest.mark.parametrize("use_rtg", [True, False])
def test_causal_attention_and_future_leakage(use_rtg):
    seed_everything(11)
    model = DecisionTransformer(dropout=0, use_rtg=use_rtg).eval()
    x = batch()
    logits, weights = model(*x, attention=True)
    for weight in weights:
        assert weight.triu(diagonal=1).count_nonzero() == 0
    x[1][:, 2:] = (x[1][:, 2:] + 1) % 4
    x[0][:, 3:] -= 50
    x[2][:, 3:] += 50
    changed, _ = model(*x)
    torch.testing.assert_close(logits[:, :3], changed[:, :3])
    if not use_rtg:
        x[2] += 800
        torch.testing.assert_close(changed, model(*x)[0])


def test_padding_keys_queries_and_loss():
    model = DecisionTransformer(dropout=0).eval()
    x = batch()
    x[-1][:, [0, 2]] = False
    logits, weights = model(*x, attention=True)
    padding = (~x[-1]).repeat_interleave(3, dim=1)[0]
    for weight in weights:
        assert torch.isfinite(weight).all()
        assert weight[..., padding].count_nonzero() == 0
        assert weight[:, :, padding, :].count_nonzero() == 0
    x[0][:, [0, 2]] += 20
    x[1][:, [0, 2]] = 3
    x[2][:, [0, 2]] += 20
    changed, _ = model(*x)
    torch.testing.assert_close(logits[x[-1]], changed[x[-1]])
    torch.testing.assert_close(masked_loss(logits, x[1], x[-1]),
                               masked_loss(changed, x[1], x[-1]))


def test_rollout_remaining_return():
    episode = rollout(RandomAgent(), 12, 9)
    np.testing.assert_allclose(episode["remaining_rtg"],
                               12 - np.r_[0, np.cumsum(episode["rewards"])])
