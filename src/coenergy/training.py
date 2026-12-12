"""Data split, loss, training loop, prediction and checkpoints."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from coenergy.data import ThermalDataset
from coenergy.models import (
    FAMILIES,
    MLPRegressor,
    Prediction,
    TargetStats,
    TCNRegressor,
)


@dataclass(frozen=True)
class Split:
    """Indices of the train, validation and test simulations."""

    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def split_indices(n: int, fractions: tuple[float, float] = (0.8, 0.1), seed: int = 0) -> Split:
    """Random split of ``n`` simulations into train / validation / test.

    Simulations are independent draws (building and protocol), so a random split
    does not leak information. The remainder after train and validation is test.
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_train, n_val = int(fractions[0] * n), int(fractions[1] * n)
    return Split(perm[:n_train], perm[n_train : n_train + n_val], perm[n_train + n_val :])


def family_loss(
    pred: Prediction, target: torch.Tensor, weights: dict[str, float] | None = None
) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss on log-indicators, averaged within each family then weighted.

    Working in log space makes the loss scale-free (W/K and hours weigh the same)
    and matches relative errors. With a predicted log-variance the loss is the
    Gaussian negative log-likelihood, so the model learns its own uncertainty;
    otherwise it is the mean squared error.

    Returns:
        The total loss and the per-family values (for logging).
    """
    weights = weights or {family: 1.0 for family in FAMILIES}
    residual = pred.indicators.log() - target.log()
    if pred.log_var is None:
        per_column = residual.pow(2)
    else:
        per_column = 0.5 * (pred.log_var + residual.pow(2) * torch.exp(-pred.log_var))
    per_column = per_column.mean(dim=0)
    parts = {family: per_column[list(idx)].mean() for family, idx in FAMILIES.items()}
    total = sum(weights[f] * v for f, v in parts.items()) / sum(weights.values())
    return total, {f: v.item() for f, v in parts.items()}


@dataclass
class TrainConfig:
    """Hyper-parameters of the training loop."""

    epochs: int = 20
    batch_size: int = 512
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 4
    max_minutes: float | None = None
    family_weights: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FAMILIES, 1.0))
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    log_every: int = 200


def _batches(ds: ThermalDataset, idx: torch.Tensor, batch_size: int, device: str):
    for start in range(0, len(idx), batch_size):
        b = idx[start : start + batch_size]
        yield (
            ds.temperature[b].to(device, non_blocking=True),
            ds.excitation[b].to(device, non_blocking=True),
            ds.indicators[b].to(device, non_blocking=True),
        )


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, ds: ThermalDataset, idx: torch.Tensor, config: TrainConfig
) -> float:
    """Average loss of ``model`` on the simulations ``idx``."""
    model.eval()
    total, count = 0.0, 0
    for t, u, y in _batches(ds, idx, 4 * config.batch_size, config.device):
        loss, _ = family_loss(model(t, u), y, config.family_weights)
        total += loss.item() * len(y)
        count += len(y)
    return total / count


def train(model: nn.Module, ds: ThermalDataset, split: Split, config: TrainConfig) -> pd.DataFrame:
    """Train ``model`` with AdamW and a one-cycle schedule, keeping the best epoch.

    Early stopping monitors the validation loss; the weights of the best epoch are
    restored at the end. Training also stops after ``config.max_minutes``.

    Returns:
        One row per epoch with train loss, validation loss, per-family training
        losses, learning rate and elapsed time.
    """
    torch.manual_seed(config.seed)
    model.to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps_per_epoch = -(-len(split.train) // config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * steps_per_epoch, pct_start=0.15
    )
    best_val, best_state, stale = float("inf"), None, 0
    history: list[dict[str, Any]] = []
    start_time = time.time()
    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = split.train[torch.randperm(len(split.train))]
        running, family_running, n_seen = 0.0, dict.fromkeys(FAMILIES, 0.0), 0
        for step, (t, u, y) in enumerate(_batches(ds, perm, config.batch_size, config.device)):
            loss, parts = family_loss(model(t, u), y, config.family_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(y)
            for f in FAMILIES:
                family_running[f] += parts[f] * len(y)
            n_seen += len(y)
            if config.log_every and step % config.log_every == 0:
                print(
                    f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}",
                    flush=True,
                )
        val = evaluate_loss(model, ds, split.val, config)
        elapsed = (time.time() - start_time) / 60
        row = {
            "epoch": epoch,
            "train_loss": running / n_seen,
            "val_loss": val,
            **{f"train_{f}": v / n_seen for f, v in family_running.items()},
            "lr": scheduler.get_last_lr()[0],
            "minutes": elapsed,
        }
        history.append(row)
        print(
            f"epoch {epoch}: train {row['train_loss']:.4f} val {val:.4f} ({elapsed:.1f} min)",
            flush=True,
        )
        if val < best_val:
            best_val, stale = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config.patience or (config.max_minutes and elapsed > config.max_minutes):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return pd.DataFrame(history).set_index("epoch")


@torch.no_grad()
def predict(
    model: nn.Module, ds: ThermalDataset, idx: torch.Tensor, batch_size: int = 4096
) -> Prediction:
    """Predict the indicators of the simulations ``idx`` (on CPU, in physical units)."""
    model.eval()
    device = next(iter(model.parameters()), torch.empty(0)).device
    preds, log_vars = [], []
    for t, u, _ in _batches(ds, idx, batch_size, str(device)):
        out = model(t, u)
        preds.append(out.indicators.cpu())
        if out.log_var is not None:
            log_vars.append(out.log_var.cpu())
    return Prediction(torch.cat(preds), torch.cat(log_vars) if log_vars else None)


_MODELS = {"TCNRegressor": TCNRegressor, "MLPRegressor": MLPRegressor}


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_kwargs: dict[str, Any],
    stats: TargetStats,
    history: pd.DataFrame | None = None,
    config: TrainConfig | None = None,
) -> None:
    """Save weights, constructor arguments, target statistics and training history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_class": type(model).__name__,
            "model_kwargs": model_kwargs,
            "stats_mean": stats.mean,
            "state_dict": model.state_dict(),
            "history": None if history is None else history.reset_index().to_dict("list"),
            "config": None if config is None else json.loads(json.dumps(asdict(config))),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, pd.DataFrame | None]:
    """Rebuild a model saved by :func:`save_checkpoint`, with its training history."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    stats = TargetStats(mean=ckpt["stats_mean"])
    model = _MODELS[ckpt["model_class"]](stats=stats, **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    history = None if ckpt["history"] is None else pd.DataFrame(ckpt["history"]).set_index("epoch")
    return model, history
