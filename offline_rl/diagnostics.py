"""Single-trajectory sanity checks and audit of archived stage-one BC."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .agents import load_agent
from .data import generate_trajectory, load_dataset
from .env import START
from .experiments import START_GROUPS, evaluate_case, write_json, write_rows
from .train import fit, seed_everything


def single_trajectory(root):
    root.mkdir(parents=True, exist_ok=True)
    episode = generate_trajectory("expert", 11, starts=(START,))
    # Validation intentionally repeats the sole sequence for this capacity check.
    dataset = {"train": [episode], "val": [episode]}
    target = float(episode["returns_to_go"][0])
    rows = []
    for kind, context, mode in (("BC", 1, "last"), ("DT", 12, "all"), ("DT", 12, "last")):
        p = dict(threads=2, epochs=240, batch_size=32, learning_rate=.003, weight_decay=0.,
                 rtg_scale=10., dropout=0., width=48, heads=3, layers=2, bc_width=128)
        spec = dict(kind=kind, context=context, loss_mode=mode, seed=11, parameters=p)
        result = fit(dataset, spec, "cpu")
        path = root / f"sanity-{kind}-{mode}.pt"
        torch.save(result, path)
        row = dict(kind=kind, loss_mode=mode, target=target,
                   **evaluate_case(load_agent(path), 2026, 0, START, target),
                   **result["history"][-1])
        row["passed"] = (row["train_accuracy"] == 1 and row["success"]
                         and row["optimality_gap"] < 1e-5)
        rows.append(row)
        print("Sanity", row, flush=True)
    for key in ["json", "csv"]:
        (write_json if key == "json" else write_rows)(root / f"sanity.{key}", rows)
    return rows


def legacy_audit(legacy, root):
    root.mkdir(parents=True, exist_ok=True)
    seed_everything(11)
    accuracies, episodes = [], []
    for file in sorted((legacy / "data").glob("Expert-*.npz")):
        seed = int(file.stem.split("-")[-1])
        agent = load_agent(legacy / "models" / f"Expert-{seed}-BC-k1.pt")
        for split, data in load_dataset(file).items():
            obs = torch.from_numpy(np.concatenate([ep["observations"] for ep in data]))
            acts = torch.from_numpy(np.concatenate([ep["actions"] for ep in data]))
            with torch.inference_mode():
                logits = agent.model.network(obs)
            accuracies.append(dict(seed=seed, split=split, accuracy=float((logits.argmax(-1) == acts).float().mean()),
                                   unique_trajectories=len({ep["observations"].tobytes() + ep["actions"].tobytes()
                                                            for ep in data}), transitions=len(acts)))
        for group, starts in START_GROUPS.items():
            for case, start in enumerate(starts):
                episodes.append(dict(seed=seed, eval_group=group,
                                      **evaluate_case(agent, 2026 + 1000 * seed, case, start, None)))
    for stem, rows in (("legacy_accuracy", accuracies), ("legacy_episodes", episodes)):
        write_json(root / f"{stem}.json", rows)
        write_rows(root / f"{stem}.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("diagnostics"))
    parser.add_argument("--legacy-dir", type=Path)
    args = parser.parse_args()
    if args.legacy_dir:
        legacy_audit(args.legacy_dir, args.output)
    if not all(row["passed"] for row in single_trajectory(args.output)):
        raise SystemExit("Single-trajectory sanity check failed")


if __name__ == "__main__":
    main()
