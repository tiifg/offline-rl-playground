"""Figures, cache validation and exports for the final demonstration."""

import hashlib
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .agents import load_agent, rollout
from .env import START, GridWorld
from .experiments import SCHEMA, read_config, specs
from .route_data import route_actions, route_targets
from .visuals import BG, COLORS, INK, PANEL, canvas, export_gif, grid, rollout_figure, static_attention_figure

MODELS = ("Random", "BC", "DT", "DT-no-RTG", "DT-shuffled-RTG", "Oracle")
NAMES = ("Random", "BC", "DT", "DT без RTG", "DT shuffle", "Oracle")
COLORS_ALL = ("#8292a8", "#f7a786", "#5edaff", "#a9a0ff", "#e7bb67", "#6ae5b1")


def complete_run(directory, config):
    directory = Path(directory)
    expected = ("summary.json", "episodes.json", "metrics.json", "training.json", "runtime.json",
                "config.json", "catalog.json", "dataset_stats.json", "route_control.json", "start_rtg.json")
    if not all((directory / file).is_file() for file in expected):
        return False
    if config != read_config(directory / "config.json"):
        return False
    for name in config["datasets"]:
        for seed in config["seeds"]:
            path = directory / "data" / f"{name}-{seed}.npz"
            if not path.is_file():
                return False
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            for spec in specs(config, name, seed):
                file = directory / "models" / f"{name}-{seed}-{spec['kind']}-k{spec['context']}-{spec['loss_mode']}.pt"
                if not file.is_file():
                    return False
                ck = torch.load(file, map_location="cpu", weights_only=True)
                if ck.get("signature") != dict(schema=SCHEMA, data_sha256=digest, spec=spec):
                    return False
    return True


def route_examples():
    fig, axes = canvas(1, 3, (11, 3.5))
    for index, (ax, (tier, (target, _))) in enumerate(zip(axes, route_targets(START).items())):
        env = GridWorld()
        env.reset(options={"start": START})
        visited = [START]
        for action in route_actions(START, tier, np.random.default_rng(2026)):
            _, _, _, _, info = env.step(action)
            visited.append(info["position"])
        grid(ax, [visited], colors=(COLORS[index],))
        ax.set_title(f"{('Низкий', 'Средний', 'Высокий')[index]} RTG  ·  {target:.2f}")
    return fig


def reward_distributions(stats, seed):
    fig, axes = canvas(1, 2, (11, 3.7))
    rows = [r for r in stats if r["split"] == "train" and r["seed"] == seed]
    bins = np.linspace(min(min(r["returns"]) for r in rows)-.5,
                       max(max(r["returns"]) for r in rows)+.5, 28)
    for i, (ax, row) in enumerate(zip(axes, rows)):
        ax.hist(row["returns"], bins=bins, color=COLORS[i], alpha=.82)
        ax.set(title=f"{row['dataset']} · seed {seed} · {row['unique_trajectories']} уникальных эпизодов",
               xlabel="Награда за эпизод", ylabel="Количество эпизодов")
        ax.grid(axis="y", alpha=.2)
    return fig


def model_comparison(summary):
    fig, axes = canvas(1, 2, (12, 4))
    x = np.arange(len(MODELS))
    for ax, dataset in zip(axes, ("Expert", "Mixed")):
        for i, (group, color) in enumerate((("ID", "#5edaff"), ("OOD", "#a9a0ff"))):
            rows = {r["kind"]: r for r in summary if r["dataset"] in {dataset, "—"} and
                    r["eval_group"] == group and r["target_label"] == "primary"}
            values = [rows[k]["mean_return_mean"] for k in MODELS]
            spread = [rows[k]["mean_return_seed_std"] or 0 for k in MODELS]
            ax.bar(x + (i-.5)*.38, values, yerr=spread, color=color, width=.36, capsize=3,
                   ecolor=INK, label=group)
        ax.set(title=dataset, ylabel="Средняя награда ± SD между seed", xticks=x, xticklabels=NAMES)
        ax.tick_params(axis="x", labelrotation=19)
        ax.legend(facecolor=PANEL, labelcolor=INK)
        ax.grid(axis="y", alpha=.2)
    return fig


def conditioning_comparison(episodes):
    fig, axes = canvas(1, 2, (12, 4))
    levels = ("tier_low", "tier_mid", "tier_high", "impossible")
    for group, ax in zip(("ID", "OOD"), axes):
        grouped = [r for r in episodes if r["dataset"] == "Mixed" and r["eval_group"] == group
                   and r["target_label"] in levels]
        seeds = sorted({r["seed"] for r in grouped})
        for i, kind in enumerate(MODELS[1:-1], 1):
            means = []
            spreads = []
            for label in levels:
                per_seed = [np.mean([r["return"] for r in grouped if r["seed"] == s
                                     and r["kind"] == kind and r["target_label"] == label]) for s in seeds]
                means.append(np.mean(per_seed))
                spreads.append(np.std(per_seed, ddof=1) if len(seeds) > 1 else 0.)
            label = NAMES[i]
            ax.errorbar(range(len(levels)), means, yerr=spreads, marker="o",
                        color=COLORS_ALL[i], lw=1.5, capsize=3, label=label)
        maxima = {(r["start_y"], r["start_x"]):r["oracle_return"] for r in grouped}
        ax.axhline(np.mean(list(maxima.values())), color=COLORS_ALL[-1], ls="--", label="Средний Oracle")
        ax.set(title=f"Mixed · {group}", ylabel="Фактическая награда", xlabel="Цель для данного старта",
               xticks=range(len(levels)), xticklabels=("Низкая", "Средняя", "Высокая", "Выше максимума"))
        ax.grid(alpha=.22)
        ax.legend(facecolor=PANEL, labelcolor=INK, fontsize=8)
    return fig


def demo_traces(directory, start=START, device="cpu"):
    directory = Path(directory)
    entries = read_config(directory / "catalog.json")
    entry = next(r for r in entries if r["dataset"] == "Mixed" and r["kind"] == "DT")
    agent = load_agent(directory / entry["file"], device)
    values = [v for v, _ in route_targets(start).values()]
    traces = [rollout(agent, v, 2026, start=start, capture_attention=True) for v in values]
    labels = [f"{name} · {value:.2f}" for name, value in zip(("Низкий", "Средний", "Высокий"), values)]
    return traces, labels


def save_demo(directory, export_directory, *, device="cpu", gif=True):
    out = Path(export_directory)
    out.mkdir(parents=True, exist_ok=True)
    traces, labels = demo_traces(directory, device=device)
    fig = rollout_figure(traces, labels)
    fig.savefig(out / "three_targets.png", dpi=125, facecolor=BG)
    plt.close(fig)
    step = min(3, len(traces[0]["decisions"]) - 1)
    fig = static_attention_figure(traces[0]["decisions"][step], step)
    fig.savefig(out / "attention.png", dpi=125, facecolor=BG)
    plt.close(fig)
    if gif:
        export_gif(out / "three_targets.gif", traces, labels)
    return out


def zip_results(directory, destination):
    directory, destination = Path(directory), Path(destination)
    tmp = destination.with_suffix(".pending")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(directory.rglob("*")):
            if file.is_file() and file.suffix not in {".resume", ".pending", ".tmp"}:
                z.write(file, file.relative_to(directory.parent))
    tmp.replace(destination)
    return destination
