"""Offline-only optimization. Validation uses supervised held-out transitions."""

import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .agents import make_model


def resolve_device(device="auto"):
    return "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)


def seed_everything(seed, threads=2):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def permuted_returns(episodes, seed):
    """Shuffle RTG once across distinct transition records, before making windows."""
    pool = np.concatenate([ep["returns_to_go"] for ep in episodes])
    shuffled = np.random.default_rng(seed).permutation(pool)
    return np.split(shuffled, np.cumsum([len(ep["actions"]) for ep in episodes])[:-1])


def Windows(episodes, context, scale, *, shuffle_seed=None):
    columns = [[] for _ in range(5)]
    returns = [ep["returns_to_go"] for ep in episodes] if shuffle_seed is None else permuted_returns(episodes, shuffle_seed)
    for ep, rtg in zip(episodes, returns):
        end = np.arange(len(ep["actions"]))
        start = np.maximum(0, end - context + 1)
        indices = start[:, None] + np.arange(context)
        mask = indices <= end[:, None]
        indices = np.where(mask, indices, 0)
        values = (np.where(mask[..., None], ep["observations"][indices], 0),
                  np.where(mask, ep["actions"][indices], 0),
                  np.where(mask, rtg[indices] / scale, 0),
                  np.where(mask, ep["timesteps"][indices], 0), mask)
        for column, value in zip(columns, values):
            column.append(value)
    return TensorDataset(*(torch.from_numpy(np.concatenate(column)) for column in columns))


def masked_loss(logits, actions, mask):
    return F.cross_entropy(logits[mask], actions[mask])


def _positions(logits, actions, mask, mode):
    if mode == "last":
        row = torch.arange(len(mask), device=mask.device)
        last = mask.sum(1) - 1
        return logits[row, last], actions[row, last]
    return logits[mask], actions[mask]


def _epoch(model, loader, device, mode, optimizer=None):
    totals = torch.zeros(4, device=device)
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            obs, actions, rtg, times, mask = (value.to(device) for value in batch)
            logits, _ = model(obs, actions, rtg, times, mask, right_padded=True)
            selected, labels = _positions(logits, actions, mask, mode)
            loss = F.cross_entropy(selected, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            endpoint, target = _positions(logits.detach(), actions, mask, "last")
            totals[0] += loss.detach() * len(labels)
            totals[1] += len(labels)
            totals[2] += (endpoint.argmax(-1) == target).sum()
            totals[3] += len(target)
    loss_sum, tokens, correct, samples = totals.tolist()
    return loss_sum / tokens, correct / samples


def fit(dataset, spec, device, *, resume_path=None, signature=None):
    p = spec["parameters"]
    seed_everything(spec["seed"], p["threads"])
    model = make_model(spec["kind"], p).to(device)
    shuffle_seed = spec["seed"] + 1306 if spec["kind"] == "DT-shuffled-RTG" else None
    train = Windows(dataset["train"], spec["context"], p["rtg_scale"], shuffle_seed=shuffle_seed)
    val = Windows(dataset["val"], spec["context"], p["rtg_scale"],
                  shuffle_seed=None if shuffle_seed is None else shuffle_seed + 1)
    generator = torch.Generator().manual_seed(spec["seed"])
    loader = DataLoader(train, batch_size=p["batch_size"], shuffle=True, generator=generator)
    validation = DataLoader(val, batch_size=p["batch_size"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    best_loss = patience_reference = float("inf")
    history = []
    elapsed = 0.
    started = time.perf_counter()
    last_clear_improvement = 0
    mode = spec.get("loss_mode", "all")
    if resume_path is not None and resume_path.is_file():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["signature"] == signature and state["device"] == device:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
            best_loss, patience_reference = state["best_loss"], state["patience_reference"]
            last_clear_improvement, elapsed = state["last_clear_improvement"], state["elapsed"]
            generator.set_state(state["loader_rng"])
            torch.set_rng_state(state["torch_rng"])
            if device == "cuda":
                torch.cuda.set_rng_state_all(state["cuda_rng"])
    for epoch in range(len(history) + 1, p["epochs"] + 1):
        if history and epoch - 1 - last_clear_improvement >= p.get("patience", p["epochs"]):
            break
        train_loss, _ = _epoch(model, loader, device, mode, optimizer=optimizer)
        _, train_accuracy = _epoch(model, DataLoader(train, batch_size=p["batch_size"]), device, "last")
        val_loss, val_accuracy = _epoch(model, validation, device, mode)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if val_loss < patience_reference - p.get("min_delta", 0):
            patience_reference, last_clear_improvement = val_loss, epoch
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                            train_accuracy=train_accuracy, val_accuracy=val_accuracy,
                            optimizer_steps=epoch * len(loader), best_epoch=best_epoch))
        if resume_path is not None:
            state = dict(signature=signature, device=device, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), best=best, history=history,
                         best_epoch=best_epoch, best_loss=best_loss, patience_reference=patience_reference,
                         last_clear_improvement=last_clear_improvement, loader_rng=generator.get_state(),
                         torch_rng=torch.get_rng_state(), elapsed=elapsed + time.perf_counter() - started)
            if device == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state_all()
            temporary = resume_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(resume_path)
    return {"spec": spec, "model": best, "history": history, "best_epoch": best_epoch,
            "training_seconds": elapsed + time.perf_counter() - started}
