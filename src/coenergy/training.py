"""Data split, loss, training loop, prediction and checkpoints.

The loop is written for one CUDA GPU but also runs on CPU (slowly, for tests):

* the whole training set is copied once to GPU memory when it fits
  (``TrainConfig.preload``), so no ``DataLoader`` and no worker processes are
  needed, which also avoids the multiprocessing pitfalls of Windows;
* mixed precision (bfloat16 when the GPU supports it, float16 with loss scaling
  otherwise) speeds up the convolutions, while the physical heads and the loss
  stay in float32;
* the full training state is saved after every epoch, so an interrupted run
  (closed notebook, reboot, ``Ctrl+C``) resumes where it stopped;
* optional sensor noise (:class:`SensorNoise`) is added to ``T_int`` and ``U`` on the
  fly, a fresh draw at every step, as in Nassif et al. (coEnergy preprint, SSRN
  6928008, section 2.1.2): the model then learns features that survive real sensors.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from coenergy.data import ThermalDataset
from coenergy.models import FAMILIES, MODEL_CLASSES, Prediction, TargetStats, build_model

#: File names inside a run folder.
LAST_STATE = "last_state.pt"
FINAL_MODEL = "model.pt"


def default_device() -> str:
    """``"cuda"`` when a CUDA GPU is visible to PyTorch, else ``"cpu"``."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def describe_device(device: str | None = None) -> str:
    """One line describing the compute device, to print at the top of a run."""
    device = device or default_device()
    if device.startswith("cuda") and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.device(device))
        return (
            f"{device}: {props.name}, {props.total_memory / 2**30:.1f} GB, "
            f"torch {torch.__version__}, CUDA {torch.version.cuda}"
        )
    return f"cpu (torch {torch.__version__}, no CUDA GPU visible)"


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


@dataclass(frozen=True)
class SensorNoise:
    """Additive Gaussian sensor noise applied to the inputs ``(T_int, U)``.

    The simulations are exact (only rounded to 0.1). Real sensors are not: the
    temperature probes used by coEnergy on site are given at +/-0.25 degC typical
    accuracy (Nassif et al., section 3.3.1), and the power meter has its own error.
    Training on noisy inputs keeps the model from relying on details that a real
    measurement would blur, and evaluating on noisy inputs tells whether the
    protocol conclusions (for instance on the heating power) still hold.

    Attributes:
        temperature_std: Standard deviation of the white noise on ``T_int`` (degC),
            drawn independently at every time step.
        temperature_offset_std: Standard deviation of a constant offset per series
            (degC): the calibration error of the probe. 0 by default, since every
            simulation starts from the same known temperature.
        power_rel_std: Relative standard deviation of the white noise on ``U``
            (only where the heating is on).
    """

    temperature_std: float = 0.1
    temperature_offset_std: float = 0.0
    power_rel_std: float = 0.01

    def apply(
        self,
        temperature: torch.Tensor,
        excitation: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return noisy copies of ``(T_int, U)`` (``(B, T)`` tensors, same device)."""

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(
                *shape, generator=generator, device=temperature.device, dtype=temperature.dtype
            )

        t = temperature + self.temperature_std * randn(*temperature.shape)
        if self.temperature_offset_std:
            t = t + self.temperature_offset_std * randn(temperature.shape[0], 1)
        u = excitation * (1 + self.power_rel_std * randn(*excitation.shape))
        return t, u.clamp_min(0)


def _noise_generator(device: torch.device, seed: int) -> torch.Generator:
    """Seeded generator on ``device``, so evaluation noise is the same at every call."""
    return torch.Generator(device=device).manual_seed(seed)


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
    weights = weights or dict.fromkeys(FAMILIES, 1.0)
    residual = pred.indicators.float().log() - target.float().log()
    if pred.log_var is None:
        per_column = residual.pow(2)
    else:
        log_var = pred.log_var.float()
        per_column = 0.5 * (log_var + residual.pow(2) * torch.exp(-log_var))
    per_column = per_column.mean(dim=0)
    parts = {family: per_column[list(idx)].mean() for family, idx in FAMILIES.items()}
    total = sum(weights[f] * v for f, v in parts.items()) / sum(weights.values())
    return total, {f: v.detach() for f, v in parts.items()}


@dataclass
class TrainConfig:
    """Hyper-parameters of the training loop.

    Attributes:
        epochs: Maximum number of passes over the training set.
        batch_size: Simulations per optimisation step.
        lr: Peak learning rate of the one-cycle schedule.
        weight_decay: AdamW weight decay.
        patience: Stop after this many epochs without validation improvement.
        max_minutes: Stop after this wall-clock budget (``None``: no limit).
        family_weights: Weight of each family in the loss.
        device: ``"cuda"``, ``"cuda:1"``, ``"cpu"``... Defaults to the GPU if any.
        amp: Use mixed precision on GPU (ignored on CPU).
        preload: Copy the data to GPU memory once: ``"auto"`` (if it fits),
            ``"yes"`` or ``"no"`` (copy each batch from RAM instead).
        seed: Seed of the weight initialisation and batch order.
        log_every: Print the running loss every ``log_every`` steps (0: never).
        eval_batch_size: Simulations per step during validation and prediction.
        noise: Sensor noise added to the inputs during training (fresh draw at
            every step) and validation (the same draw at every epoch), or
            ``None`` for the exact simulated series.
    """

    epochs: int = 20
    batch_size: int = 1024
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 5
    max_minutes: float | None = None
    family_weights: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FAMILIES, 1.0))
    device: str = field(default_factory=default_device)
    amp: bool = True
    preload: str = "auto"
    seed: int = 0
    log_every: int = 200
    eval_batch_size: int = 8192
    noise: SensorNoise | None = None


class _BatchSource:
    """Serve ``(T_int, U, y)`` batches on the compute device.

    Either the three tensors live on the GPU (preloaded) and batches are plain
    indexing, or they stay in RAM and each batch is gathered, pinned and copied
    asynchronously.
    """

    def __init__(self, ds: ThermalDataset, device: str, preload: str = "auto") -> None:
        self.device = torch.device(device)
        tensors = (ds.temperature, ds.excitation, ds.indicators)
        on_gpu = self.device.type == "cuda"
        if preload == "auto" and on_gpu:
            needed = sum(t.numel() * t.element_size() for t in tensors)
            free, _ = torch.cuda.mem_get_info(self.device)
            preload = "yes" if needed < 0.5 * free else "no"
        self.preloaded = on_gpu and preload == "yes"
        if self.preloaded:
            tensors = tuple(t.to(self.device) for t in tensors)
        self.tensors = tensors
        self.pin = on_gpu and not self.preloaded

    def batches(self, idx: torch.Tensor, batch_size: int) -> Iterator[tuple[torch.Tensor, ...]]:
        if self.preloaded:
            idx = idx.to(self.device)
        for start in range(0, len(idx), batch_size):
            b = idx[start : start + batch_size]
            out = []
            for t in self.tensors:
                x = t[b]
                if self.pin:
                    x = x.pin_memory()
                out.append(x.to(self.device, non_blocking=True))
            yield tuple(out)


def _amp_settings(config: TrainConfig) -> tuple[bool, torch.dtype]:
    if not (config.amp and torch.device(config.device).type == "cuda"):
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


@torch.no_grad()
def _evaluate(
    model: nn.Module, source: _BatchSource, idx: torch.Tensor, config: TrainConfig
) -> tuple[float, dict[str, float]]:
    model.eval()
    use_amp, amp_dtype = _amp_settings(config)
    total = torch.zeros((), device=source.device)
    parts_sum = {f: torch.zeros((), device=source.device) for f in FAMILIES}
    gen = _noise_generator(source.device, config.seed + 1) if config.noise else None
    for t, u, y in source.batches(idx, config.eval_batch_size):
        if config.noise is not None:
            t, u = config.noise.apply(t, u, gen)
        with torch.autocast(source.device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(t, u)
        loss, parts = family_loss(pred, y, config.family_weights)
        total += loss.detach() * len(y)
        for f in FAMILIES:
            parts_sum[f] += parts[f] * len(y)
    n = len(idx)
    return total.item() / n, {f: v.item() / n for f, v in parts_sum.items()}


def evaluate_loss(
    model: nn.Module, ds: ThermalDataset, idx: torch.Tensor, config: TrainConfig
) -> float:
    """Average loss of ``model`` on the simulations ``idx``."""
    source = _BatchSource(ds, config.device, preload="no")
    return _evaluate(model.to(config.device), source, idx, config)[0]


def _config_dict(config: TrainConfig) -> dict[str, Any]:
    return json.loads(json.dumps(asdict(config)))


def train(
    model: nn.Module,
    ds: ThermalDataset,
    split: Split,
    config: TrainConfig,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Train ``model`` with AdamW and a one-cycle schedule, keeping the best epoch.

    Early stopping monitors the validation loss; the weights of the best epoch are
    restored at the end. Training also stops after ``config.max_minutes``.

    Args:
        model: Model to train (moved to ``config.device``).
        ds: All simulations; only ``split.train`` and ``split.val`` are used.
        split: Train / validation / test indices.
        config: Hyper-parameters.
        checkpoint_dir: If given, the full training state is written to
            ``<checkpoint_dir>/last_state.pt`` after every epoch.
        resume: Restart from ``last_state.pt`` when it exists (same ``epochs``
            required, since the learning-rate schedule depends on it).

    Returns:
        One row per epoch with train and validation losses (total and per family),
        learning rate, throughput and elapsed time.
    """
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.to(device)
    use_amp, amp_dtype = _amp_settings(config)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and amp_dtype == torch.float16)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    steps_per_epoch = -(-len(split.train) // config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * steps_per_epoch, pct_start=0.15
    )

    best_val, best_state, stale, start_epoch, prior_minutes = float("inf"), None, 0, 1, 0.0
    history: list[dict[str, Any]] = []
    state_path = Path(checkpoint_dir) / LAST_STATE if checkpoint_dir else None
    if state_path is not None and resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["config"]["epochs"] != config.epochs:
            raise ValueError(
                f"{state_path} was made with epochs={state['config']['epochs']}; "
                "use the same value to resume, or resume=False to start over"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_val, best_state, stale = state["best_val"], state["best_state"], state["stale"]
        history = state["history"]
        start_epoch = state["epoch"] + 1
        prior_minutes = history[-1]["minutes"] if history else 0.0
        if state["finished"]:
            start_epoch = config.epochs + 1
        print(f"Resuming from {state_path} after epoch {state['epoch']}", flush=True)

    source = _BatchSource(ds, config.device, config.preload)
    print(
        f"Training on {describe_device(config.device)} | "
        f"data {'in GPU memory' if source.preloaded else 'streamed from RAM'} | "
        f"mixed precision: {amp_dtype if use_amp else 'off'} | "
        f"{len(split.train):,} train / {len(split.val):,} val, {steps_per_epoch} steps/epoch",
        flush=True,
    )
    g = torch.Generator().manual_seed(config.seed)
    for _ in range(1, start_epoch):  # keep the same batch order after a resume
        torch.randperm(len(split.train), generator=g)
    start_time = time.time()
    finished = False
    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        epoch_start = time.time()
        perm = split.train[torch.randperm(len(split.train), generator=g)]
        running = torch.zeros((), device=device)
        family_running = {f: torch.zeros((), device=device) for f in FAMILIES}
        n_seen = 0
        for step, (t, u, y) in enumerate(source.batches(perm, config.batch_size)):
            if config.noise is not None:
                t, u = config.noise.apply(t, u)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(t, u)
            loss, parts = family_loss(pred, y, config.family_weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.detach() * len(y)
            for f in FAMILIES:
                family_running[f] += parts[f] * len(y)
            n_seen += len(y)
            if config.log_every and step % config.log_every == 0:
                print(
                    f"  epoch {epoch} step {step}/{steps_per_epoch} loss {loss.item():.4f}",
                    flush=True,
                )
        val, val_parts = _evaluate(model, source, split.val, config)
        epoch_seconds = time.time() - epoch_start
        elapsed = prior_minutes + (time.time() - start_time) / 60
        row = {
            "epoch": epoch,
            "train_loss": running.item() / n_seen,
            "val_loss": val,
            **{f"train_{f}": v.item() / n_seen for f, v in family_running.items()},
            **{f"val_{f}": v for f, v in val_parts.items()},
            "lr": scheduler.get_last_lr()[0],
            "samples_per_s": n_seen / epoch_seconds,
            "minutes": elapsed,
        }
        history.append(row)
        improved = val < best_val
        if improved:
            best_val, stale = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        print(
            f"epoch {epoch}/{config.epochs}: train {row['train_loss']:.4f} val {val:.4f}"
            f"{' (best)' if improved else ''} | {epoch_seconds:.0f} s, "
            f"{row['samples_per_s']:,.0f} sim/s | total {elapsed:.1f} min",
            flush=True,
        )
        out_of_time = config.max_minutes is not None and elapsed > config.max_minutes
        finished = stale >= config.patience or out_of_time or epoch == config.epochs
        if state_path is not None:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_path.with_suffix(".tmp")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val": best_val,
                    "best_state": best_state,
                    "stale": stale,
                    "history": history,
                    "config": _config_dict(config),
                    "finished": finished,
                },
                tmp,
            )
            tmp.replace(state_path)  # atomic: a crash never leaves a half-written file
        if finished:
            if stale >= config.patience:
                print(f"Early stop: no validation gain for {config.patience} epochs", flush=True)
            elif out_of_time:
                print(f"Stopped: time budget of {config.max_minutes} min reached", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return pd.DataFrame(history).set_index("epoch")


@torch.no_grad()
def predict(
    model: nn.Module,
    ds: ThermalDataset,
    idx: torch.Tensor,
    batch_size: int = 8192,
    noise: SensorNoise | None = None,
    seed: int = 0,
) -> Prediction:
    """Predict the indicators of the simulations ``idx`` (returned on CPU, physical units).

    Runs in float32 on the device the model sits on.

    Args:
        model: Trained model.
        ds: All simulations.
        idx: Simulations to predict.
        batch_size: Simulations per step.
        noise: Sensor noise added to the inputs before prediction (``None``: none).
        seed: Seed of the noise, so that two models can be compared on the same
            noisy measurements.
    """
    model.eval()
    device = next(iter(model.parameters()), None)
    device = device.device if device is not None else torch.device("cpu")
    source = _BatchSource(ds, str(device), preload="no")
    preds, log_vars = [], []
    gen = _noise_generator(device, seed) if noise is not None else None
    for t, u, _ in source.batches(idx, batch_size):
        if noise is not None:
            t, u = noise.apply(t, u, gen)
        out = model(t, u)
        preds.append(out.indicators.float().cpu())
        if out.log_var is not None:
            log_vars.append(out.log_var.float().cpu())
    return Prediction(torch.cat(preds), torch.cat(log_vars) if log_vars else None)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_kwargs: dict[str, Any],
    stats: TargetStats,
    history: pd.DataFrame | None = None,
    config: TrainConfig | None = None,
) -> None:
    """Save weights, constructor arguments, target statistics and training history.

    Weights are stored on CPU, so a model trained on GPU reloads on any machine.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_class": type(model).__name__,
            "model_kwargs": model_kwargs,
            "stats_mean": stats.mean.cpu(),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "history": None if history is None else history.reset_index().to_dict("list"),
            "config": None if config is None else _config_dict(config),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, pd.DataFrame | None]:
    """Rebuild a model saved by :func:`save_checkpoint`, with its training history."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    stats = TargetStats(mean=ckpt["stats_mean"])
    model = MODEL_CLASSES[ckpt["model_class"]](stats=stats, **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    history = None if ckpt["history"] is None else pd.DataFrame(ckpt["history"]).set_index("epoch")
    return model, history


def fit_or_load(
    model_name: str,
    model_kwargs: dict[str, Any],
    ds: ThermalDataset,
    split: Split,
    stats: TargetStats,
    config: TrainConfig,
    run_dir: str | Path,
    retrain: bool = False,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train a model and save it, or reload it if this was already done.

    The notebook calls this for every model, so it can be re-run at no cost once
    training is over:

    * ``<run_dir>/model.pt`` exists and ``retrain`` is false: reload it.
    * otherwise train, resuming from ``<run_dir>/last_state.pt`` after an
      interruption, then save ``model.pt`` (weights of the best epoch).

    Args:
        model_name: A key of :data:`coenergy.models.MODEL_CLASSES`.
        model_kwargs: Constructor arguments, stored in the checkpoint.
        ds: All simulations.
        split: Train / validation / test indices.
        stats: Training-set statistics.
        config: Hyper-parameters.
        run_dir: Folder of this model's checkpoints.
        retrain: Discard any saved state and train from scratch.

    Returns:
        The model on CPU, in evaluation mode, and its training history.
    """
    run_dir = Path(run_dir)
    final = run_dir / FINAL_MODEL
    if retrain and run_dir.exists():
        shutil.rmtree(run_dir)
    if final.exists():
        print(f"Loading {final}", flush=True)
        model, history = load_checkpoint(final)
        assert history is not None
        return model, history
    model = build_model(model_name, stats, **model_kwargs)
    history = train(model, ds, split, config, checkpoint_dir=run_dir, resume=True)
    model.cpu().eval()
    save_checkpoint(final, model, model_kwargs, stats, history, config)
    print(f"Saved {final}", flush=True)
    return model, history
