"""Dataset, evaluation and rollout graphics using real experiment outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from .env import ACTIONS, BONUSES, COLS, GOAL, HORIZON, ROWS, WALLS

BG = "#101724"
PANEL = "#192437"
INK = "#e7efff"
MUTED = "#a9bad3"
COLORS = ("#5edaff", "#f7a786", "#a9a0ff", "#6ae5b1")
DATASET_COLORS = dict(zip(("Random", "Medium", "Expert", "Mixed"), COLORS))
MODEL_COLORS = dict(zip(("DT", "BC", "DT-no-RTG", "Random"), COLORS))


def canvas(rows=1, cols=1, size=(10, 4), **kwargs):
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained", **kwargs)
    fig.patch.set_facecolor(BG)
    for ax in np.asarray(axes).reshape(-1):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
        ax.title.set_color(INK)
        for spine in ax.spines.values():
            spine.set_color("#35445c")
    return fig, axes


def _legend(ax, **kwargs):
    ax.legend(facecolor=PANEL, edgecolor="#38445c", labelcolor=INK, fontsize=8, **kwargs)


def grid(ax, paths, labels=(), colors=COLORS, collected=()):
    for y, x in WALLS:
        ax.add_patch(Rectangle((x - .5, y - .5), 1, 1, facecolor="#43536e", linewidth=0))
    remaining = set(BONUSES) - set(collected)
    if remaining:
        y, x = np.asarray(sorted(remaining)).T
        ax.scatter(x, y, marker="D", s=58, c="#ffc66c", zorder=4)
    ax.scatter(GOAL[1], GOAL[0], marker="*", s=190, c="#69e8ad", zorder=4)
    for index, path in enumerate(paths):
        y, x = np.asarray(path).T
        color = colors[index % len(colors)]
        ax.plot(x, y, c=color, lw=2.2, alpha=.94, marker=".", ms=3, zorder=5,
                label=labels[index] if labels else None)
        ax.scatter(x[0], y[0], s=44, facecolors=PANEL, edgecolors=color, zorder=6)
        ax.scatter(x[-1], y[-1], s=65, c=color, edgecolors=BG, zorder=7)
    ax.set(xlim=(-.5, COLS - .5), ylim=(ROWS - .5, -.5), xticks=range(COLS),
           yticks=range(ROWS), aspect="equal")
    ax.set_xticks(np.arange(-.5, COLS), minor=True)
    ax.set_yticks(np.arange(-.5, ROWS), minor=True)
    ax.grid(which="minor", color="#2a3950", lw=.65)


def dataset_figures(stats, selected_episodes, seed):
    fig, axes = canvas(2, 2, (12, 8))
    returns_ax, length_ax, state_ax, action_ax = axes.flat
    rows = [row for row in stats if row["split"] == "train" and row["seed"] == seed]
    bins = np.histogram_bin_edges(np.concatenate([row["returns"] for row in rows]), bins=24)
    positions = np.arange(len(ACTIONS))
    bar_width = .75 / len(rows)
    for index, row in enumerate(rows):
        name = row["dataset"]
        color = DATASET_COLORS[name]
        returns_ax.hist(row["returns"], bins=bins, weights=np.ones(row["episodes"]) / row["episodes"],
                        histtype="step", lw=2, label=name, color=color)
        length_ax.hist(row["lengths"], bins=np.arange(.5, HORIZON + 1.5),
                       weights=np.ones(row["episodes"]) / row["episodes"],
                       histtype="step", lw=2, color=color)
        state_ax.bar(name, row["unique_markov_states"], color=color, alpha=.8)
        state_ax.scatter(name, row["unique_position_bonus_states"], c=INK, marker="_", s=210, zorder=4)
        counts = np.asarray(row["action_counts"]) / row["transitions"]
        action_ax.bar(positions + (index - (len(rows) - 1) / 2) * bar_width, counts,
                      width=bar_width, color=color, label=name)
    returns_ax.set(title="Итоговая награда", xlabel="Награда за эпизод", ylabel="Доля эпизодов")
    length_ax.set(title="Длина эпизода", xlabel="Шаги", ylabel="Доля эпизодов")
    state_ax.set(title="Покрытие наблюдавшихся состояний", ylabel="Уникальные состояния")
    state_ax.text(.03, .95, "Белая отметка · позиция и бонусы без времени",
                  transform=state_ax.transAxes, ha="left", va="top", fontsize=8, color=MUTED)
    action_ax.set(title="Частоты действий", ylabel="Доля переходов", xticks=positions, xticklabels=ACTIONS)
    _legend(returns_ax, loc="upper right")

    route_fig, route_axes = canvas(1, len(selected_episodes), (3.4 * len(selected_episodes), 3.4))
    for ax, (policy, episode) in zip(np.asarray(route_axes).reshape(-1), selected_episodes.items()):
        path = np.rint(episode["observations"][:, :2] * [ROWS - 1, COLS - 1]).astype(int).tolist()
        from .env import transition
        y, x = path[-1]
        mask = sum(int(bit) << i for i, bit in enumerate(episode["observations"][-1, 3:]))
        path.append(transition(y, x, mask, int(episode["actions"][-1]))[:2])
        grid(ax, [path])
        ax.set_title(f"{policy.capitalize()}  ·  R = {sum(episode['rewards']):.2f}")
    return fig, route_fig


def experiment_figure(summary, metrics, config):
    fig, axes = canvas(1, 3, (16, 5))
    quality, context, conditioning = axes
    names = config["datasets"]
    sides = np.arange(len(names))
    for index, kind in enumerate(("DT", "BC", "DT-no-RTG")):
        selected = {row["dataset"]: row for row in summary if row["kind"] == kind
                    and row["target_label"] == "primary"
                    and row["context"] == (1 if kind == "BC" else config["main_context"])}
        if not selected:
            continue
        vals = [selected[name]["mean_return_mean"] for name in names]
        errors = [selected[name]["mean_return_seed_std"] or 0 for name in names]
        quality.bar(sides + (index - 1) * .24, vals, width=.23, label=kind,
                    color=MODEL_COLORS[kind], yerr=errors, capsize=2, ecolor=INK)
    random_row = next(row for row in summary if row["kind"] == "Random")
    quality.axhline(random_row["mean_return_mean"], color=MODEL_COLORS["Random"], ls="--", label="Random")
    quality.set(title="Агенты по датасетам", ylabel="Средняя награда", xticks=sides, xticklabels=names)
    _legend(quality, loc="best")

    selected = sorted((row for row in summary if row["kind"] == "DT"
                       and row["dataset"] == config["context_dataset"]
                       and row["target_label"] == "primary"), key=lambda row: row["context"])
    context.errorbar([row["context"] for row in selected], [row["mean_return_mean"] for row in selected],
                     yerr=[row["mean_return_seed_std"] or 0 for row in selected],
                     color=COLORS[0], marker="o", capsize=4)
    context.set(title=f"Длина контекста · {config['context_dataset']}", xlabel="K, шаги",
                ylabel="Средняя награда", xticks=[row["context"] for row in selected])
    sweep = [row for row in metrics if row["kind"] == "DT" and row["dataset"] == config["context_dataset"]
             and row["context"] == config["main_context"] and row["target_label"] != "primary"]
    for index, seed in enumerate(config["seeds"]):
        series = sorted((row for row in sweep if row["seed"] == seed), key=lambda row: row["target"])
        for out_of_range, marker in ((False, "o"), (True, "X")):
            points = [row for row in series if row["target_label"].startswith("ood") == out_of_range]
            conditioning.scatter([r["target"] for r in points], [r["mean_return"] for r in points],
                                 marker=marker, color=COLORS[index % len(COLORS)],
                                 label=(f"seed {seed}" if not out_of_range else None), s=33)
        conditioning.plot([r["target"] for r in series], [r["mean_return"] for r in series],
                          lw=.8, alpha=.4, color=COLORS[index % len(COLORS)])
    conditioning.scatter([], [], c=INK, marker="X", label="За пределами")
    conditioning.set(title=f"Целевой RTG · {config['context_dataset']}", xlabel="Заданный RTG",
                     ylabel="Полученная награда")
    _legend(conditioning, loc="best")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    return fig


def rollout_figure(episodes, labels, frame=None):
    fig, axes = canvas(1, len(episodes) + 1, (4.6 * (len(episodes) + 1), 4))
    for index, (episode, label, ax) in enumerate(zip(episodes, labels, axes[:-1])):
        step = len(episode["rewards"]) if frame is None else min(frame, len(episode["rewards"]))
        path = episode["positions"][:step + 1]
        collected = [position for position, event in zip(path[1:], episode["bonuses"]) if event]
        grid(ax, [path], colors=(COLORS[index],), collected=collected)
        earned = sum(episode["rewards"][:step])
        remaining = episode["remaining_rtg"][step]
        ax.set_title(f"{label}\nШаг {step}  ·  Награда {earned:+.2f}  ·  RTG {remaining:+.2f}", fontsize=10)
        values = np.r_[0, np.cumsum(episode["rewards"])]
        axes[-1].plot(np.arange(step + 1), values[:step + 1], label=label, c=COLORS[index], lw=2)
        axes[-1].scatter(step, values[step], c=COLORS[index], s=27)
    axes[-1].set(title="Накопленная награда", xlabel="Шаг", ylabel="Награда",
                 xlim=(0, max(len(ep["rewards"]) for ep in episodes)))
    axes[-1].grid(alpha=.25)
    _legend(axes[-1])
    return fig


def export_gif(path, episodes, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame in range(1 + max(len(episode["rewards"]) for episode in episodes)):
        fig = rollout_figure(episodes, labels, frame)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB"))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=230, loop=0)
    return path


def static_attention_figure(decision, step, layer=0, head=0):
    """Matplotlib diagnostics for a single decision, independent of widgets."""
    fig, (attention, actions) = canvas(1, 2, (11, 5), gridspec_kw={"width_ratios": [2, 1]})
    labels = decision.token_labels
    image = attention.imshow(decision.attention[layer, head], cmap="magma", vmin=0, vmax=1)
    attention.set(title=f"Attention · шаг {step} · слой {layer + 1} · голова {head + 1}",
                  xlabel="Ключ", ylabel="Запрос", xticks=range(len(labels)), yticks=range(len(labels)),
                  xticklabels=labels, yticklabels=labels)
    attention.tick_params(axis="x", labelrotation=90)
    scale = fig.colorbar(image, ax=attention, shrink=.68)
    scale.ax.tick_params(colors=MUTED)
    colors = [COLORS[0] if index == decision.action else "#425d84" for index in range(len(ACTIONS))]
    actions.bar(ACTIONS, decision.probabilities, color=colors)
    actions.set(title="Вероятности действий", ylabel="Вероятность", ylim=(0, 1))
    actions.grid(axis="y", alpha=.2)
    actions.set_axisbelow(True)
    return fig


def learning_figure(rows, dataset, seed):
    fig, axes = canvas(1, 3, (14, 4))
    groups = {}
    for row in rows:
        if row["dataset"] == dataset and row["seed"] == seed:
            groups.setdefault((row["kind"], row["context"], row["loss_mode"]), []).append(row)
    for index, ((kind, context, mode), curve) in enumerate(groups.items()):
        x = [r["optimizer_steps"] for r in curve]
        color = COLORS[index % len(COLORS)]
        ls = "-" if index < len(COLORS) else "--"
        label = f"{kind} · K={context} · {mode}"
        for ax, field in zip(axes, ("train_loss", "val_loss", "train_accuracy")):
            ax.plot(x, [r[field] for r in curve], color=color, ls=ls, label=label)
        axes[2].plot(x, [r["val_accuracy"] for r in curve], color=color, ls=":", lw=1.6)
    for ax, title in zip(axes, ("Train cross-entropy", "Validation cross-entropy", "Точность действий")):
        ax.set(title=title, xlabel="Шаги оптимизатора")
        ax.grid(alpha=.22)
    axes[2].set(ylim=(0, 1.03), ylabel="Сплошная / штриховая — train, пунктир — val")
    _legend(axes[0], loc="best")
    return fig


def challenge_figure(summary, config):
    fig, axes = canvas(1, 2, (13, 4.7))
    main = config["main_context"]
    kinds = (("BC", "last"), ("DT", "all"), ("DT", "last"),
             ("DT-no-RTG", "all"), ("DT-shuffled-RTG", "all"))
    names = config["datasets"]
    centers = np.arange(len(names))
    for ax, group in zip(axes, ("ID", "OOD")):
        rows = [r for r in summary if r["target_label"] == "primary" and r["eval_group"] == group]
        for j, (kind, mode) in enumerate(kinds):
            lookup = {r["dataset"]: r for r in rows if r["kind"] == kind and r["loss_mode"] == mode
                      and r["context"] == (1 if kind == "BC" else main)}
            if lookup:
                ax.bar(centers + (j-2)*.145, [lookup[n]["mean_optimality_gap_mean"] for n in names],
                       width=.14, color=COLORS[j % 4], alpha=1 if j < 4 else .48, label=f"{kind} · {mode}")
        for kind, ls in (("Oracle", "-"), ("Random", "--")):
            row = next(r for r in rows if r["kind"] == kind)
            ax.axhline(row["mean_optimality_gap_mean"], label=kind, color=INK, ls=ls, lw=1)
        ax.set(title=group, ylabel="Средний optimality gap", xticks=centers, xticklabels=names)
        ax.grid(axis="y", alpha=.2)
    _legend(axes[0], loc="upper left", ncol=2)
    return fig


def rtg_challenge_figure(rows, dataset, seed, start, context, *, group="OOD"):
    selected = [r for r in rows if r["dataset"] == dataset and r["seed"] == seed
                and (r["start_y"], r["start_x"]) == tuple(start) and r["context"] == context
                and r["eval_group"] == group and r["target_label"] != "primary"
                and r["kind"] in {"DT", "DT-shuffled-RTG"} and r["target"] is not None]
    if not selected:
        raise ValueError(f"No sweep for {dataset}, seed {seed}, start {start}")
    fig, ax = canvas(size=(8.5, 5))
    low, high, oracle = (selected[0][key] for key in ("train_return_min", "train_return_max", "oracle_return"))
    ax.axvspan(low, high, color=COLORS[2], alpha=.15, label="Диапазон train")
    for boundary in (low, high):
        ax.axvline(boundary, color=COLORS[2], alpha=.65, lw=.8)
    ax.axvline(oracle, color=COLORS[3], ls="--", label=f"Максимум {oracle:.2f}")
    left, right = min(r["target"] for r in selected), max(r["target"] for r in selected)
    ax.plot([left, right], [left, right], color=MUTED, ls=":", label="y = x")
    kinds = list(dict.fromkeys((r["kind"], r["loss_mode"]) for r in selected))
    for index, (kind, mode) in enumerate(kinds):
        curve = sorted((r for r in selected if r["kind"] == kind and r["loss_mode"] == mode),
                       key=lambda r: r["target"])
        if curve:
            ax.plot([r["target"] for r in curve], [r["return"] for r in curve],
                    marker="o", markersize=4, color=COLORS[index % len(COLORS)], label=f"{kind} · {mode}")
    ax.set(title=f"{dataset} · {group} · старт {tuple(start)} · seed {seed}", xlabel="Целевой RTG",
           ylabel="Фактическая награда")
    ax.text(.02, .02, "Достижимых целей выше train max " + ("нет" if oracle <= high + 1e-4 else "есть"),
            transform=ax.transAxes, color=INK, fontsize=9)
    _legend(ax, loc="best")
    return fig


def context_figure(summary, dataset):
    fig, ax = canvas(size=(8, 4))
    for group, color in zip(("ID", "OOD"), COLORS):
        selected = sorted((row for row in summary if row["dataset"] == dataset and row["kind"] == "DT"
                           and row["loss_mode"] == "all" and row["target_label"] == "primary"
                           and row["eval_group"] == group), key=lambda row: row["context"])
        ax.errorbar([row["context"] for row in selected], [row["mean_optimality_gap_mean"] for row in selected],
                    yerr=[row["mean_optimality_gap_seed_std"] or 0 for row in selected],
                    marker="o", color=color, label=group, capsize=3)
    ax.set(title=f"Длина контекста · {dataset}", xlabel="K, шаги", ylabel="Средний optimality gap")
    ax.grid(alpha=.22)
    _legend(ax)
    return fig
