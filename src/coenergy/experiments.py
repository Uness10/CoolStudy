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
from coenergy.training import Split, TrainConfig, fit_or_load, split_indices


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


#: Recipes by name. ``*-small`` versions are for quick checks on CPU.
RECIPES: dict[str, Recipe] = {
    "mlp": Recipe(
        "MLPRegressor",
        {"hidden": 256},
        {"epochs": 15, "batch_size": 1024, "lr": 2e-3, "patience": 4},
    ),
    "tcn": Recipe(
        "TCNRegressor",
        {"channels": 128, "n_blocks": 6, "kernel_size": 5, "dropout": 0.0, "hidden": 128},
        {"epochs": 30, "batch_size": 1024, "lr": 2e-3, "patience": 6, "max_minutes": 240},
    ),
    "mlp-small": Recipe(
        "MLPRegressor", {"hidden": 64}, {"epochs": 2, "batch_size": 256, "log_every": 0}
    ),
    "tcn-small": Recipe(
        "TCNRegressor",
        {"channels": 16, "n_blocks": 3, "hidden": 32},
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
    **overrides: Any,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train (or reload) the model of recipe ``name`` in ``<models_dir>/<name>/``.

    Args:
        name: Key of :data:`RECIPES`.
        ds: All simulations.
        split: Train / validation / test indices.
        stats: Training-set statistics.
        models_dir: Parent folder of the run folders.
        retrain: Discard saved checkpoints and train from scratch.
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
        Path(models_dir) / name,
        retrain=retrain,
    )
