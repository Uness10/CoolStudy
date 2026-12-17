"""Named training recipes shared by the notebook and the command line.

A recipe fixes the model class, its constructor arguments and the training
hyper-parameters, so that ``coenergy-train tcn`` in a terminal and
``run_experiment("tcn", ...)`` in the notebook produce the same model in the same
folder (``models/<name>/``), and either one can pick up the other's checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
from torch import nn

from coenergy.config import MODELS_DIR
from coenergy.data import ThermalDataset
from coenergy.models import TargetStats
from coenergy.training import SensorNoise, Split, TrainConfig, fit_or_load, split_indices


@dataclass(frozen=True)
class Recipe:
    """A model and how to train it."""

    model_name: str
    model_kwargs: dict[str, Any]
    train_kwargs: dict[str, Any] = field(default_factory=dict)

    def config(self, **overrides: Any) -> TrainConfig:
        """Training configuration of the recipe, with optional overrides."""
        cfg = TrainConfig(**self.train_kwargs)
        return replace(cfg, **{k: v for k, v in overrides.items() if v is not None})


_TCN_KWARGS: dict[str, Any] = {
    "channels": 128,
    "n_blocks": 6,
    "kernel_size": 5,
    "dropout": 0.0,
    "hidden": 128,
}
_TCN_TRAIN: dict[str, Any] = {
    "epochs": 30,
    "batch_size": 1024,
    "lr": 2e-3,
    "patience": 6,
    "max_minutes": 240,
}

#: Recipes by name. ``*-small`` versions are for quick checks on CPU.
#:
#: * ``tcn``: main model, trained on the exact simulated series.
#: * ``tcn-noise``: same model trained with sensor noise on ``T_int`` and ``U``
#:   (:class:`~coenergy.training.SensorNoise` defaults), as in the coEnergy preprint.
#: * ``cnn-gru``: the preprint's CNN-GRU architecture, for comparison with the TCN.
RECIPES: dict[str, Recipe] = {
    "mlp": Recipe(
        "MLPRegressor",
        {"hidden": 256},
        {"epochs": 15, "batch_size": 1024, "lr": 2e-3, "patience": 4},
    ),
    "tcn": Recipe("TCNRegressor", _TCN_KWARGS, _TCN_TRAIN),
    "tcn-noise": Recipe("TCNRegressor", _TCN_KWARGS, {**_TCN_TRAIN, "noise": SensorNoise()}),
    "cnn-gru": Recipe(
        "CNNGRURegressor",
        {"channels": 64, "n_conv": 2, "kernel_size": 5, "gru_hidden": 128, "gru_layers": 2},
        {**_TCN_TRAIN, "lr": 1e-3},
    ),
    "mlp-small": Recipe(
        "MLPRegressor", {"hidden": 64}, {"epochs": 2, "batch_size": 256, "log_every": 0}
    ),
    "tcn-small": Recipe(
        "TCNRegressor",
        {"channels": 16, "n_blocks": 3, "hidden": 32},
        {"epochs": 2, "batch_size": 256, "log_every": 0},
    ),
    "tcn-noise-small": Recipe(
        "TCNRegressor",
        {"channels": 16, "n_blocks": 3, "hidden": 32},
        {"epochs": 2, "batch_size": 256, "log_every": 0, "noise": SensorNoise()},
    ),
    "cnn-gru-small": Recipe(
        "CNNGRURegressor",
        {"channels": 16, "n_conv": 1, "gru_hidden": 16, "gru_layers": 1, "hidden": 32},
        {"epochs": 2, "batch_size": 256, "log_every": 0},
    ),
}


def standard_split(ds: ThermalDataset) -> tuple[Split, TargetStats]:
    """The 80 / 10 / 10 split (seed 0) and training statistics used everywhere."""
    split = split_indices(len(ds), fractions=(0.8, 0.1), seed=0)
    return split, TargetStats.from_indicators(ds.indicators[split.train])


def run_experiment(
    name: str,
    ds: ThermalDataset,
    split: Split,
    stats: TargetStats,
    models_dir: str | Path = MODELS_DIR,
    retrain: bool = False,
    run_name: str | None = None,
    **overrides: Any,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train (or reload) the model of recipe ``name`` in ``<models_dir>/<run_name>/``.

    Args:
        name: Key of :data:`RECIPES`.
        ds: All simulations.
        split: Train / validation / test indices.
        stats: Training-set statistics.
        models_dir: Parent folder of the run folders.
        retrain: Discard saved checkpoints and train from scratch.
        run_name: Folder name of the run (default: ``name``). Used to keep variants
            of a recipe apart, such as ``tcn-4h`` trained on 4-hour series.
        **overrides: :class:`~coenergy.training.TrainConfig` fields to change
            (``epochs``, ``batch_size``, ``device``...). ``None`` values are ignored.
    """
    recipe = RECIPES[name]
    return fit_or_load(
        recipe.model_name,
        recipe.model_kwargs,
        ds,
        split,
        stats,
        recipe.config(**overrides),
        Path(models_dir) / (run_name or name),
        retrain=retrain,
    )


def duration_run_name(recipe: str, hours: float | None) -> str:
    """Run folder of ``recipe`` trained on the first ``hours`` of each test.

    ``None`` (or the full 8 h) is the recipe's own folder.
    """
    if hours is None or hours >= 8:
        return recipe
    return f"{recipe}-{hours:g}h"


def find_duration_runs(
    recipe: str = "tcn", models_dir: str | Path = MODELS_DIR
) -> dict[float, Path]:
    """Trained models of the test-duration study, by duration in hours.

    Looks for ``<models_dir>/<recipe>-<h>h/model.pt`` and ``<models_dir>/<recipe>/model.pt``
    (the full 8-hour model).
    """
    models_dir = Path(models_dir)
    runs: dict[float, Path] = {}
    full = models_dir / recipe / "model.pt"
    if full.exists():
        runs[8.0] = full
    for path in models_dir.glob(f"{recipe}-*h/model.pt"):
        tag = path.parent.name[len(recipe) + 1 : -1]
        try:
            runs[float(tag)] = path
        except ValueError:
            continue
    return dict(sorted(runs.items()))
