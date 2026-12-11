import json

import numpy as np
import torch

from offline_rl.experiments import read_config, run


def test_repeated_pipeline(tmp_path):
    config = read_config("configs/demo.json")
    config.update(profile="test", seeds=[11], datasets=["Expert"], train_transitions=256,
                  val_transitions=128, main_context=1, contexts=[1], target_quantiles=[0, 1])
    config["training"].update(epochs=1, width=12, heads=3, layers=1)
    first, second = [run(config, tmp_path / trial, device="cpu") for trial in ("a", "b")]
    for filename in ("episodes.json", "training.json", "dataset_stats.json"):
        assert json.loads((first / filename).read_text()) == json.loads((second / filename).read_text())
    for file in (first / "models").glob("*.pt"):
        a = torch.load(file, weights_only=True)["model"]
        b = torch.load(second / "models" / file.name, weights_only=True)["model"]
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    for left, right in zip(json.loads((first / "metrics.json").read_text()),
                           json.loads((second / "metrics.json").read_text())):
        assert np.isfinite(left.pop("training_seconds"))
        right.pop("training_seconds")
        assert left == right
