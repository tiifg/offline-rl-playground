"""Paired experiments with frozen datasets and validation-selected checkpoints."""

import argparse
import csv
import hashlib
import itertools
import json
import platform
from collections import defaultdict
from pathlib import Path

import gymnasium
import numpy as np
import torch

from .agents import OracleAgent, RandomAgent, load_agent, rollout
from .data import optimal, build_dataset, dataset_statistics, load_dataset, save_dataset
from .env import BONUSES, HORIZON, TEST_STARTS, TRAIN_STARTS, VAL_STARTS
from .train import fit, resolve_device, seed_everything

from .route_data import ROUTE_START_GROUPS, build_route_dataset, route_targets, start_rtg_statistics

SCHEMA = 4
METRICS = ("mean_return", "std_return", "success_rate", "mean_length",
           "collision_rate", "mean_collisions", "mean_bonuses", "mean_oracle_return",
           "mean_optimality_gap", "training_seconds")


def read_config(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def run_path(root, config):
    canonical = json.dumps({"schema": SCHEMA, "config": config}, sort_keys=True).encode()
    return Path(root) / f"{config['profile']}-{hashlib.sha256(canonical).hexdigest()[:10]}"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def specs(config, name, seed):
    context = config["main_context"]
    models = [("BC", 1, "last"), ("DT", context, config.get("dt_loss", "all")), ("DT-no-RTG", context, config.get("dt_loss", "all"))]
    if config.get("compare_losses"):
        models.append(("DT", context, "last" if config.get("dt_loss", "all") == "all" else "all"))
    if config.get("rtg_shuffle"):
        models.append(("DT-shuffled-RTG", context, config.get("dt_loss", "all")))
    if name == config["context_dataset"]:
        models.extend(("DT", size, config.get("dt_loss", "all")) for size in config["contexts"] if size != context)
    for kind, size, mode in models:
        parameters = config["training"].copy()
        if kind == "BC":
            parameters.update(config.get("bc_training", {}))
        yield dict(dataset=name, seed=seed, kind=kind, context=size, loss_mode=mode, parameters=parameters)


def target_settings(config, training):
    returns = np.asarray([episode["returns_to_go"][0] for episode in training])
    lo, hi = float(returns.min()), float(returns.max())
    targets = {"primary": float(np.quantile(returns, config["main_quantile"]))}
    targets.update({f"q{q:g}": float(np.quantile(returns, q)) for q in config["target_quantiles"]})
    return targets, lo, hi


START_GROUPS = {"ID": TRAIN_STARTS, "validation": VAL_STARTS, "OOD": TEST_STARTS}
RTG_EPS = 1e-4


def rtg_category(target, low, high, oracle):
    if target is None:
        return None
    if target > oracle + RTG_EPS:
        return "above_oracle"
    if low - RTG_EPS <= target <= high + RTG_EPS:
        return "within_train"
    return "outside_train_attainable"


def evaluate_case(agent, seed_base, case, start, target):
    oracle = optimal(*start, 0, HORIZON)[0]
    episode = rollout(agent, 0.0 if target is None else target, seed_base + case, start=start)
    earned = sum(episode["rewards"])
    positions = [pos for pos, event in zip(episode["positions"][1:], episode["bonuses"]) if event]
    bonus_mask = sum(1 << BONUSES.index(pos) for pos in positions)
    return {"case": case, "eval_seed": seed_base + case, "start_y": start[0],
            "start_x": start[1], "return": earned, "oracle_return": oracle,
            "optimality_gap": max(0., oracle - earned), "success": int(episode["terminated"]),
            "length": len(episode["rewards"]), "collisions": sum(episode["collisions"]),
            "bonuses": sum(episode["bonuses"]), "bonus_mask": bonus_mask,
            "actions": "".join(str(d.action) for d in episode["decisions"])}


def sweep_settings(targets, low, high, oracle, margin):
    values = {label: target for label, target in targets.items() if label.startswith("q")}
    values["below_train"] = min(low, oracle) - margin
    if oracle > high + RTG_EPS:
        values["above_train_attainable"] = (high + oracle) / 2
    values["oracle_boundary"] = oracle
    values["above_oracle"] = oracle + margin
    return values


def metrics(rows, duration):
    returns = [row["return"] for row in rows]
    lengths = [row["length"] for row in rows]
    return {"mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "mean_length": float(np.mean(lengths)),
            "collision_rate": sum(row["collisions"] for row in rows) / sum(lengths),
            "mean_bonuses": float(np.mean([row["bonuses"] for row in rows])),
            "mean_collisions": float(np.mean([row["collisions"] for row in rows])),
            "mean_oracle_return": float(np.mean([row["oracle_return"] for row in rows])),
            "mean_optimality_gap": float(np.mean([row["optimality_gap"] for row in rows])),
            "training_seconds": duration, "episodes": len(rows)}


def aggregate(rows):
    groups = defaultdict(list)
    columns = ("dataset", "kind", "context", "loss_mode", "eval_group", "target_label", "rtg_category")
    for row in rows:
        groups[tuple(row[col] for col in columns)].append(row)
    summary = []
    for key, group in groups.items():
        out = dict(zip(columns, key), seeds=len(group), total_episodes=sum(row["episodes"] for row in group))
        for metric in (*METRICS, "target"):
            values = [row[metric] for row in group if row[metric] is not None]
            out[f"{metric}_mean"] = float(np.mean(values)) if values else None
            out[f"{metric}_seed_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(out)
    return summary


def route_control(rows):
    groups = defaultdict(dict)
    keys = ("dataset", "kind", "seed", "eval_group", "start_y", "start_x", "context", "loss_mode")
    for row in rows:
        if row["target_label"].startswith("tier_"):
            groups[tuple(row[field] for field in keys)][row["target_label"][5:]] = row
    report = []
    for group, tiers in groups.items():
        low, mid, high = (tiers[tier] for tier in ("low", "mid", "high"))
        ordered = (low, mid, high)
        report.append(dict(zip(keys, group),
                           all_reached=all(row["success"] for row in ordered),
                           distinct_paths=len({row["actions"] for row in ordered}),
                           exact_bonus_tiers=[row["bonuses"] for row in ordered] == [0, 1, 3],
                           strict_ascending=low["return"] < mid["return"] - RTG_EPS < high["return"] - 2*RTG_EPS,
                           low_return=low["return"], mid_return=mid["return"], high_return=high["return"],
                           high_gap=high["optimality_gap"]))
    return report


def run(config, root="runs", device="auto"):
    if not 1 <= config["main_context"] <= HORIZON or any(
        not 1 <= k <= HORIZON for k in config["contexts"]
    ):
        raise ValueError(f"Context must be within 1..{HORIZON}")
    device = resolve_device(device)
    seed_everything(config["seeds"][0], config["training"]["threads"])
    directory = run_path(root, config)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "models").mkdir(exist_ok=True)
    write_json(directory / "config.json", config)

    paired = config.get("paired_routes", False)
    start_groups = ROUTE_START_GROUPS if paired else START_GROUPS
    build = build_route_dataset if paired else build_dataset
    # Complete the data collection phase before fitting the first agent.
    pairs = list(itertools.product(config["datasets"], config["seeds"]))
    data_paths, stats, support = {}, [], []
    for name, seed in pairs:
        path = directory / "data" / f"{name}-{seed}.npz"
        if not path.exists():
            dataset = build(name, seed, config["train_transitions"], config["val_transitions"])
            temp = path.with_suffix(".pending.npz")
            save_dataset(temp, dataset)
            temp.replace(path)
        data_paths[name, seed] = path
        for split, episodes in load_dataset(path).items():
            stats.append(dict(dataset=name, seed=seed, split=split, **dataset_statistics(episodes)))
            if paired:
                support.extend(dict(dataset=name, seed=seed, split=split, **row)
                               for row in start_rtg_statistics(episodes))
    if paired:
        write_json(directory / "start_rtg.json", support)
        write_rows(directory / "start_rtg.csv", support)
    write_json(directory / "dataset_stats.json", stats)

    catalog, training_log = [], []
    for name, seed in pairs:
        ds_path = data_paths[name, seed]
        dataset = load_dataset(ds_path)
        digest = hashlib.sha256(ds_path.read_bytes()).hexdigest()
        targets, low, high = target_settings(config, dataset["train"])
        for spec in specs(config, name, seed):
            kind, context, mode = spec["kind"], spec["context"], spec["loss_mode"]
            path = directory / "models" / f"{name}-{seed}-{kind}-k{context}-{mode}.pt"
            signature = dict(schema=SCHEMA, data_sha256=digest, spec=spec)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
            partial = path.with_suffix(".resume")
            if checkpoint is None or checkpoint["signature"] != signature:
                print(f"Train {name:<6} seed={seed:<3} {kind:<9} K={context} loss={mode}", flush=True)
                checkpoint = fit(dataset, spec, device, resume_path=partial if config.get("resume_epochs") else None,
                                 signature=signature)
                checkpoint.update(signature=signature, training_device=device, torch_version=str(torch.__version__))
                temp = path.with_suffix(".pending")
                torch.save(checkpoint, temp)
                temp.replace(path)
            partial.unlink(missing_ok=True)
            catalog.append(dict(dataset=name, seed=seed, kind=kind, context=context, loss_mode=mode,
                                train_return_min=low, train_return_max=high,
                                best_epoch=checkpoint["best_epoch"],
                                file=str(path.relative_to(directory)), target=targets["primary"],
                                training_seconds=checkpoint["training_seconds"],
                                training_device=checkpoint["training_device"],
                                torch_version=checkpoint["torch_version"]))
            training_log.extend(dict(dataset=name, seed=seed, kind=kind, context=context, loss_mode=mode, **epoch)
                                for epoch in checkpoint["history"])
    write_json(directory / "catalog.json", catalog)
    write_json(directory / "training.json", training_log)
    write_rows(directory / "training.csv", training_log)

    results, raw, ranges = [], [], []
    for model in catalog:
        name, seed, kind, context, mode = (model[key] for key in ("dataset", "seed", "kind", "context", "loss_mode"))
        train = load_dataset(data_paths[name, seed])["train"]
        targets, low, high = target_settings(config, train)
        conditioned = kind in {"DT", "DT-shuffled-RTG"}
        agent = load_agent(directory / model["file"], device=device)
        for group, starts in start_groups.items():
            buckets = defaultdict(list)
            for case, start in enumerate(starts):
                oracle = optimal(*start, 0, HORIZON)[0]
                settings = {"primary": targets["primary"] if conditioned else None}
                if group in {"ID", "OOD"} and conditioned and context == config["main_context"]:
                    settings.update(sweep_settings(targets, low, high, oracle, config["ood_margin"]))
                    if kind == "DT" and mode == config.get("dt_loss", "all"):
                        ranges.append(dict(dataset=name, seed=seed, eval_group=group,
                                           start_y=start[0], start_x=start[1], oracle_return=oracle,
                                           train_min=low, train_max=high,
                                           below_train_attainable=True,
                                           above_train_attainable=oracle > high + RTG_EPS))
                if paired and group != "validation" and context == (1 if kind == "BC" else config["main_context"]):
                    settings.update({f"tier_{tier}": value for tier, (value, _) in route_targets(start).items()})
                    settings["impossible"] = oracle + config["ood_margin"]
                cached = {}
                for label, target in settings.items():
                    category = rtg_category(target, low, high, oracle)
                    cache_key = target if conditioned else None
                    if cache_key not in cached:
                        cached[cache_key] = evaluate_case(agent, config["eval_seed"] + 1000 * seed,
                                                          case, start, cache_key)
                    row = dict(dataset=name, seed=seed, kind=kind, context=context, loss_mode=mode,
                               eval_group=group, target_label=label, target=target, rtg_category=category,
                               train_return_min=low, train_return_max=high, **cached[cache_key])
                    raw.append(row)
                    buckets[(label, None if label == "primary" else category)].append(row)
            for (label, category), cases in buckets.items():
                target_values = [row["target"] for row in cases if row["target"] is not None]
                results.append(dict(dataset=name, seed=seed, kind=kind, context=context,
                                    loss_mode=mode, eval_group=group, target_label=label,
                                    target=float(np.mean(target_values)) if target_values else None,
                                    rtg_category=category, **metrics(cases, model["training_seconds"])))

    for seed, (kind, agent), (group, starts) in itertools.product(
            config["seeds"], (("Random", RandomAgent()), ("Oracle", OracleAgent())), start_groups.items()):
        shared = dict(dataset="—", seed=seed, kind=kind, context=0, loss_mode="—", eval_group=group,
                      target_label="primary", target=None, rtg_category=None,
                      train_return_min=None, train_return_max=None)
        cases = [evaluate_case(agent, config["eval_seed"] + 1000 * seed, case, start, None)
                 for case, start in enumerate(starts)]
        results.append(dict(shared, **metrics(cases, 0.0)))
        raw.extend(dict(shared, **case) for case in cases)
    write_json(directory / "rtg_ranges.json", ranges)
    write_rows(directory / "rtg_ranges.csv", ranges)

    if paired:
        controls = route_control(raw)
        write_json(directory / "route_control.json", controls)
        write_rows(directory / "route_control.csv", controls)

    summary = aggregate(results)
    for stem, rows in (("episodes", raw), ("metrics", results), ("summary", summary)):
        write_rows(directory / f"{stem}.csv", rows)
        write_json(directory / f"{stem}.json", rows)
    write_json(directory / "runtime.json", {
        "device": device, "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "gymnasium": gymnasium.__version__,
    })
    print(f"Results: {directory}", flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/demo.json")
    parser.add_argument("--output", default="runs")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    run(read_config(args.config), args.output, args.device)


if __name__ == "__main__":
    main()
