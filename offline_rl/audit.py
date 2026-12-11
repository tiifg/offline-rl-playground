"""Reproduce the audit of the supplied three-seed GPU experiment."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .agents import History, load_agent, rollout
from .data import generate_trajectory, load_dataset
from .env import TRAIN_STARTS
from .experiments import read_config, write_json, write_rows
from .route_data import start_rtg_statistics
from .train import seed_everything


def audit(source, output, diagnostic=None):
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(11, threads=1)
    episodes = read_config(source / "episodes.json")
    metrics = read_config(source / "metrics.json")
    catalog = read_config(source / "catalog.json")
    training = read_config(source / "training.json")
    manifest = []
    support = []
    comparisons = []
    divergences = []
    for path in sorted((source / "data").glob("*.npz")):
        dataset, seed = path.stem.split("-")
        parts = load_dataset(path)
        for split, rows in parts.items():
            support.extend(dict(dataset=dataset, seed=int(seed), split=split, **r)
                           for r in start_rtg_statistics(rows))
    for row in catalog:
        dataset, seed, kind, context, mode = (row[k] for k in ("dataset", "seed", "kind", "context", "loss_mode"))
        path = source / row["file"]
        ck = torch.load(path, weights_only=True, map_location="cpu")
        ds = source / "data" / f"{dataset}-{seed}.npz"
        check = hashlib.sha256(ds.read_bytes()).hexdigest() == ck["signature"]["data_sha256"]
        manifest.append(dict(dataset=dataset, seed=seed, kind=kind, file=row["file"],
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             matches_dataset=check, best_epoch=ck["best_epoch"],
                             epochs=len(ck["history"]), schema=ck["signature"]["schema"]))
        assert check and ck["signature"]["spec"] == ck["spec"] and ck["best_epoch"] == row["best_epoch"]
        agent = load_agent(path)
        key = ("dataset", "seed", "kind", "context", "loss_mode")
        match = lambda other: all(other[k] == row[k] for k in key)
        trace = sorted((r for r in training if match(r)), key=lambda r:r["epoch"])
        best = next(r for r in trace if r["epoch"] == row["best_epoch"])
        assert best["val_loss"] == min(r["val_loss"] for r in trace)
        for r in metrics:
            if match(r) and r["target_label"] == "primary":
                comparisons.append(dict(**r, best_epoch=row["best_epoch"], train_loss=best["train_loss"],
                                        val_loss=best["val_loss"], train_accuracy=best["train_accuracy"],
                                        val_accuracy=best["val_accuracy"], last_val_loss=trace[-1]["val_loss"]))
        if kind != "DT":
            continue
        rng = np.random.default_rng(seed)
        supported = {obs.tobytes() for ep in load_dataset(ds)["train"] for obs in ep["observations"]}
        for start in TRAIN_STARTS:
            ep = generate_trajectory("expert", seed, starts=(start,))
            target = float(ep["returns_to_go"][0])
            first_error = len(ep["actions"])
            for index in range(len(ep["actions"])):
                inputs = History(list(ep["observations"][:index + 1]), list(ep["actions"][:index]),
                                 list(ep["returns_to_go"][:index + 1]))
                if agent.act(inputs, rng).action != ep["actions"][index]:
                    first_error = index
                    break
            closed = rollout(agent, target, seed, start=start)
            # Check coverage at the same physical time and cumulative bonus mask.
            visited = []
            mask = 0
            from .env import BONUSES, COLS, HORIZON, ROWS
            for index, (y, x) in enumerate(closed["positions"][:-1]):
                if index and closed["bonuses"][index-1]:
                    mask |= 1 << BONUSES.index((y, x))
                obs = np.array([y/(ROWS-1), x/(COLS-1), index/HORIZON,
                                *(bool(mask & (1 << bit)) for bit in range(len(BONUSES)))], dtype=np.float32)
                visited.append(obs.tobytes() in supported)
            divergences.append(dict(dataset=dataset, seed=seed, start_y=start[0], start_x=start[1],
                                    expert_target=target, first_teacher_disagreement=first_error,
                                    expert_length=len(ep["actions"]), policy_length=len(closed["rewards"]),
                                    training_state_fraction=float(np.mean(visited)),
                                    closed_return=sum(closed["rewards"]), collisions=sum(closed["collisions"])))
    sweep = []
    grouped = {}
    for r in episodes:
        if r["kind"] == "DT" and r["target"] is not None and r["target_label"] != "primary":
            key = tuple(r[k] for k in ("dataset","seed","eval_group","start_y","start_x"))
            grouped.setdefault(key, []).append(r)
    for key, rows in grouped.items():
        by_target = {r["target"]: r["return"] for r in rows if r["rtg_category"] != "above_oracle"}
        seq = sorted(by_target.items())
        sweep.append(dict(zip(("dataset","seed","eval_group","start_y","start_x"),key),
                          feasible_targets=len(seq),
                          decreasing_pairs=sum(a[1] > b[1] + 1e-4 for i,a in enumerate(seq) for b in seq[i+1:]),
                          tested_pairs=len(seq)*(len(seq)-1)//2))
    for name, rows in (("archive_checkpoint_audit", manifest), ("archive_start_rtg", support),
                       ("archive_loss_vs_rollout", comparisons), ("archive_compounding", divergences),
                       ("archive_rtg_ordering", sweep)):
        write_json(output / f"{name}.json", rows)
        write_rows(output / f"{name}.csv", rows)
    primary = [r for r in episodes if r["kind"] == "DT" and r["target_label"] == "primary"]
    detail = dict(checkpoints=len(manifest), primary_above_max=sum(r["rtg_category"]=="above_oracle" for r in primary),
                  primary_episodes=len(primary),
                  inverted_fixed_start_sweeps=sum(r["decreasing_pairs"]>0 for r in sweep),
                  total_fixed_start_sweeps=len(sweep))
    if diagnostic:
        detail["matching_seed11_data"] = {
            name: (source/"data"/f"{name}-11.npz").read_bytes() == (diagnostic/"data"/f"{name}-11.npz").read_bytes()
            for name in ("Expert","Mixed")
        }
    write_json(output / "archive_audit_summary.json", detail)
    print(detail, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("diagnostics/final"))
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    audit(args.source, args.output, args.diagnostic)
