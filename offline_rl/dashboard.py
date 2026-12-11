"""Live ipywidgets inference and trace playback for Jupyter and Google Colab."""

import html
import json
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from IPython.display import FileLink, HTML, clear_output, display
from plotly.subplots import make_subplots

from .agents import OracleAgent, RandomAgent, load_agent, rollout
from .data import optimal
from .experiments import RTG_EPS
from .env import ACTIONS, HORIZON, STARTS, GridWorld
from .route_data import CONFIRM_STARTS, route_targets
from .visuals import BG, COLORS, INK, PANEL, export_gif, rollout_figure


def detail_figure(episodes, names, step):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Вероятности следующего действия", "Оставшийся RTG"))
    for index, (episode, name) in enumerate(zip(episodes, names)):
        color = COLORS[index]
        limit = min(step, len(episode["rewards"]))
        if step < len(episode["decisions"]):
            decision = episode["decisions"][step]
            if decision.probabilities is not None:
                widths = [2 if index == decision.action else 0 for index in range(len(ACTIONS))]
                fig.add_trace(go.Bar(name=name, x=ACTIONS, y=decision.probabilities,
                                     marker=dict(color=color, line=dict(color=INK, width=widths))), row=1, col=1)
        fig.add_trace(go.Scatter(name=name, x=list(range(limit + 1)),
                                 y=episode["remaining_rtg"][:limit + 1], mode="lines+markers",
                                 line=dict(color=color), showlegend=False), row=1, col=2)
    if not any(trace.type == "bar" for trace in fig.data):
        fig.add_annotation(text="Эпизод завершён", x=.21, y=.55, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(title_text="Шаг", row=1, col=2)
    fig.update_yaxes(range=[0, 1], tickformat=".0%", row=1, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL,
                      height=345, margin=dict(l=48, r=28, b=55, t=55),
                      legend=dict(orientation="h", y=-.22))
    return fig


def attention_figure(decision, layer, head):
    labels = decision.token_labels
    weights = decision.attention[layer, head]
    fig = go.Figure(go.Heatmap(z=weights, x=labels, y=labels, zmin=0, zmax=1,
                               colorscale=[[0, "#182337"], [.4, "#3876c8"], [1, "#7af4ee"]],
                               hovertemplate="Запрос: %{y}<br>Ключ: %{x}<br>Вес: %{z:.3f}<extra></extra>"))
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=PANEL, height=490,
                      margin=dict(l=52, r=32, b=65, t=45), xaxis_title="Ключ", yaxis_title="Запрос",
                      title=f"Self-attention · слой {layer + 1} · голова {head + 1}")
    fig.update_yaxes(autorange="reversed")
    return fig


def build_dashboard(directory, *, device="cpu", export_directory=None, renderer=None):
    directory = Path(directory)
    with (directory / "catalog.json").open(encoding="utf-8") as file:
        catalog = json.load(file)
    export_directory = Path(export_directory) if export_directory else directory / "exports"
    with (directory / "config.json").open(encoding="utf-8") as file:
        paired = json.load(file).get("paired_routes", False)
    lookup = {row["file"]: row for row in catalog}
    datasets = list(dict.fromkeys(row["dataset"] for row in catalog))
    style = {"description_width": "initial"}
    layout = widgets.Layout(flex="1 1 165px", min_width="145px")

    def selector(default_kind):
        dataset = widgets.Dropdown(options=datasets, value="Mixed" if "Mixed" in datasets else datasets[0],
                                   description="Датасет", style=style, layout=layout)
        agent = widgets.Dropdown(description="Агент", style=style, layout=layout)

        def refresh(*_):
            rows = [row for row in catalog if row["dataset"] == dataset.value]
            agent.options = [("Random", "random"), ("Oracle", "oracle")] + [
                (f"{row['kind']}  ·  K={row['context']} · {row.get('loss_mode', 'all')} · seed {row['seed']}", row["file"]) for row in rows
            ]
            agent.value = next((row["file"] for row in rows if row["kind"] == default_kind), "random")
        refresh()
        dataset.observe(refresh, names="value")
        return dataset, agent

    left_data, left_agent = selector("DT")
    right_data, right_agent = selector("BC")
    mode = widgets.Dropdown(options=[("Два агента", "pair"), ("Oracle Challenge", "oracle"),
                                     ("Один агент · два RTG", "rtg"), ("Один агент · три RTG", "triple"),
                                     ("Один агент", "single")],
                            value="triple" if paired else "oracle", description="Режим", style=style, layout=layout)
    target = widgets.FloatText(value=lookup.get(left_agent.value, {}).get("target", 10.0),
                               description="Целевой RTG", style=style, layout=layout)
    target_b = widgets.FloatText(value=target.value + 4, description="Целевой RTG B",
                                 style=style, layout=layout)
    target_c = widgets.FloatText(value=target.value + 8, description="Целевой RTG C",
                                 style=style, layout=layout)
    preset = widgets.Button(description="Цели 0 / 1 / 3 бонуса", icon="sliders")
    seed = widgets.BoundedIntText(value=2026, min=0, max=2**31 - 1, description="Seed среды",
                                  style=style, layout=layout)
    start = widgets.Dropdown(options=[("По seed", None), *[(str(pos), pos) for pos in (*STARTS, *(CONFIRM_STARTS if paired else ()))]],
                             value=(3, 0), description="Старт (y, x)", style=style, layout=layout)
    run = widgets.Button(description="Запустить", icon="play", button_style="info")
    save = widgets.Button(description="Скачать GIF", icon="download", disabled=True)
    step = widgets.IntSlider(min=0, max=0, description="Шаг", style=style, continuous_update=False,
                             layout=widgets.Layout(width="min(420px, 100%)"))
    play = widgets.Play(min=0, max=0, interval=500, disabled=True)
    widgets.jslink((play, "value"), (step, "value"))
    agent_attn = widgets.Dropdown(options=[("Агент A", 0), ("Агент B", 1)], description="Attention",
                                  style=style, layout=layout)
    layers = widgets.Dropdown(options=[1], value=1, description="Слой", style=style, layout=layout)
    heads = widgets.Dropdown(options=[1], value=1, description="Голова", style=style, layout=layout)
    status = widgets.HTML()
    display_plot, attention_plot, download = widgets.Output(), widgets.Output(), widgets.Output()
    episodes, names = [], []
    cached_agents = {"random": RandomAgent(), "oracle": OracleAgent()}
    updating = False

    def show_attention(*_):
        if updating:
            return
        with attention_plot:
            clear_output(wait=True)
            index = agent_attn.value
            if index is None or index >= len(episodes):
                print("У выбранного агента нет карты attention.")
                return
            ep = episodes[index]
            if step.value >= len(ep["decisions"]):
                print("В этом кадре агент уже завершил эпизод.")
                return
            decision = ep["decisions"][step.value]
            if decision.attention is not None:
                attention_figure(decision, layers.value - 1, heads.value - 1).show(renderer=renderer)
            else:
                print("У выбранного агента нет карты attention.")

    def show_step(*_):
        if updating or not episodes:
            return
        with display_plot:
            clear_output(wait=True)
            fig = rollout_figure(episodes, names, step.value)
            display(fig)
            plt.close(fig)
            detail_figure(episodes, names, step.value).show(renderer=renderer)
        show_attention()

    def update_attention(*_):
        nonlocal updating
        if updating:
            return
        updating = True
        index = agent_attn.value
        decisions = episodes[index]["decisions"] if index is not None and index < len(episodes) else []
        example = decisions[0].attention if decisions else None
        shape = example.shape[:2] if example is not None else (1, 1)
        for widget, dimension in zip((layers, heads), shape):
            value = widget.value
            widget.options = range(1, dimension + 1)
            widget.value = min(value or 1, dimension)
        updating = False
        show_attention()

    def select_tiers(_=None):
        selected_start = start.value
        if selected_start is None:
            _, info = GridWorld().reset(seed=seed.value, options={"random_start": True})
            selected_start = info["position"]
        targets = route_targets(selected_start)
        for widget, tier in zip((target, target_b, target_c), ("low", "mid", "high")):
            widget.value = targets[tier][0]

    def run_episode(_):
        nonlocal updating
        selections = [(left_agent.value, target.value)]
        if mode.value == "pair":
            selections.append((right_agent.value, target.value))
        elif mode.value == "oracle":
            selections.append(("oracle", target.value))
        elif mode.value in {"rtg", "triple"}:
            selections.append((left_agent.value, target_b.value))
            if mode.value == "triple":
                selections.append((left_agent.value, target_c.value))
        if not all(np.isfinite(value) for _, value in selections):
            status.value = "Введите конечное значение RTG."
            return
        run.disabled = True
        status.value = "Вычисляю траектории…"
        try:
            new_episodes, new_names = [], []
            for index, (key, requested) in enumerate(selections):
                if key not in cached_agents:
                    cached_agents[key] = load_agent(directory / key, device=device)
                model = lookup.get(key)
                descriptor = key.capitalize() if model is None else f"{model['kind']} / {model['dataset']}"
                new_names.append(f"{'ABC'[index]} · {descriptor}")
                new_episodes.append(rollout(cached_agents[key], requested, seed.value, start=start.value,
                                            capture_attention=True))
            updating = True
            episodes[:] = new_episodes
            names[:] = new_names
            step.max = play.max = max(len(ep["rewards"]) for ep in episodes)
            step.value = play.value = 0
            agent_attn.options = [(name, index) for index, name in enumerate(names)]
            agent_attn.value = 0
            play.disabled = save.disabled = False
            initial = episodes[0]["positions"][0]
            maximum = optimal(*initial, 0, HORIZON)[0]
            lines = [f"<strong>Старт {initial} · seed {seed.value} · максимум {maximum:+.2f}</strong>"]
            for name, ep, (key, requested) in zip(names, episodes, selections):
                model = lookup.get(key, {})
                earned = sum(ep["rewards"])
                gap = max(0., maximum - earned)
                flags = ["выше максимума" if requested > maximum + RTG_EPS else "в пределах максимума"]
                if "train_return_min" in model:
                    is_in = model["train_return_min"] - RTG_EPS <= requested <= model["train_return_max"] + RTG_EPS
                    flags.append("в диапазоне train" if is_in else "вне диапазона train")
                if model.get("kind") not in {"DT", "DT-shuffled-RTG"}:
                    flags.append("RTG — внешний показатель")
                lines.append(html.escape(f"{name} · задано {requested:+.2f} · получено {earned:+.2f} "
                                         f"· gap {gap:.2f} · " + " · ".join(flags)))
            status.value = "<br>".join(lines)
            updating = False
            update_attention()
            show_step()
        except (ValueError, RuntimeError, OSError) as exc:
            status.value = html.escape(str(exc))
        finally:
            updating = False
            run.disabled = False

    def save_animation(_):
        save.disabled = True
        try:
            with download:
                clear_output(wait=True)
                path = export_gif(export_directory / "rollout.gif", episodes, names)
                try:
                    from google.colab import files
                except ImportError:
                    display(FileLink(str(path)))
                else:
                    files.download(str(path))
        finally:
            save.disabled = False

    def compare_changed(change=None):
        right_data.disabled = right_agent.disabled = mode.value != "pair"
        target_b.disabled = mode.value not in {"rtg", "triple"}
        target_c.disabled = mode.value != "triple"
        preset.disabled = mode.value != "triple"
        if mode.value == "triple":
            select_tiers()

    preset.on_click(select_tiers)
    run.on_click(run_episode)
    save.on_click(save_animation)
    mode.observe(compare_changed, names="value")
    compare_changed()
    start.observe(lambda _: select_tiers() if mode.value == "triple" else None, names="value")
    seed.observe(lambda _: select_tiers() if mode.value == "triple" and start.value is None else None, names="value")
    step.observe(show_step, names="value")
    agent_attn.observe(update_attention, names="value")
    layers.observe(show_attention, names="value")
    heads.observe(show_attention, names="value")
    theme = f"""
    <style>
    .offline-rl-panel {{ background: {BG}; color: {INK}; }}
    .offline-rl-panel .widget-label {{ color: {INK}; }}
    .offline-rl-panel select, .offline-rl-panel input {{
      background: {PANEL}; color: {INK}; border-color: #43536e;
    }}
    </style>
    """
    heading = HTML(theme + f'<div style="background:{BG};color:{INK};border-left:4px solid {COLORS[0]};'
                   'padding:16px 22px;font:600 19px system-ui">Offline RL Playground '
                   '<span style="font-size:13px;font-weight:400;color:#a9bad3"> / GridWorld</span></div>')
    row = lambda *items: widgets.HBox(items, layout=widgets.Layout(flex_flow="row wrap", gap="8px"))
    body = widgets.VBox([row(left_data, left_agent, right_data, right_agent), row(target, target_b, target_c, seed, start),
                         row(mode, preset, run, save), status, row(play, step), display_plot,
                         row(agent_attn, layers, heads), attention_plot, download],
                        layout=widgets.Layout(gap="9px", padding="12px"))
    body.add_class("offline-rl-panel")
    display(heading, body)
    run_episode(None)
    return body


def build_sweep_browser(directory):
    """Browse measured RTG curves for individual ID and OOD starts."""
    from .visuals import rtg_challenge_figure

    directory = Path(directory)
    with (directory / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    with (directory / "episodes.json").open(encoding="utf-8") as file:
        episodes = json.load(file)
    settings = list(dict.fromkeys((r["eval_group"], r["start_y"], r["start_x"])
                                 for r in episodes if r["target_label"] == "oracle_boundary"))
    start = widgets.Dropdown(options=[(f"{group} · ({y}, {x})", (group, y, x))
                                      for group, y, x in settings],
                             value=next(case for case in settings if case[0] == "OOD"), description="Старт")
    data = widgets.Dropdown(options=config["datasets"], value=config["context_dataset"], description="Датасет")
    seed = widgets.Dropdown(options=config["seeds"], description="Seed")
    graph = widgets.Output()

    def update(*_):
        group, y, x = start.value
        with graph:
            clear_output(wait=True)
            fig = rtg_challenge_figure(episodes, data.value, seed.value, (y, x), config["main_context"], group=group)
            display(fig)
            plt.close(fig)

    for widget in (start, data, seed):
        widget.observe(update, names="value")
    box = widgets.VBox([widgets.HBox([data, start, seed]), graph])
    display(box)
    update()
    return box
