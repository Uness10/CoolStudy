"""Command line entry point: ``uv run coenergy-train tcn``.

Trains a recipe of :mod:`coenergy.experiments` outside Jupyter (handy for a long
GPU run), then prints and saves the test metrics per indicator family. The model
lands in ``models/<recipe>/model.pt``, where the notebook finds it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from coenergy.config import MODELS_DIR, default_data_source
from coenergy.data import load_dataset
from coenergy.experiments import RECIPES, run_experiment, standard_split
from coenergy.metrics import constraint_violations, per_family_metrics, per_indicator_metrics
from coenergy.models import count_parameters
from coenergy.training import default_device, describe_device, predict


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("recipe", choices=sorted(RECIPES), help="model recipe to train")
    p.add_argument("--data", type=Path, default=None, help="data folder or zip (default: auto)")
    p.add_argument("--max-batches", type=int, default=None, help="load only N batches")
    p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: GPU if any)")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--retrain", action="store_true", help="ignore saved checkpoints")
    return p


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, train, evaluate on the test set."""
    args = _parser().parse_args(argv)
    print(describe_device(args.device), flush=True)
    t0 = time.time()
    source = args.data if args.data is not None else default_data_source()
    ds = load_dataset(source, max_batches=args.max_batches)
    print(f"{len(ds):,} simulations loaded in {time.time() - t0:.0f} s", flush=True)
    split, stats = standard_split(ds)
    model, history = run_experiment(
        args.recipe,
        ds,
        split,
        stats,
        models_dir=args.models_dir,
        retrain=args.retrain,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_minutes=args.max_minutes,
        device=args.device,
        amp=False if args.no_amp else None,
    )
    print(f"{count_parameters(model):,} parameters, {len(history)} epochs", flush=True)
    pred = predict(model.to(args.device or default_device()), ds, split.test)
    per_indicator = per_indicator_metrics(
        ds.indicators[split.test], pred.indicators, ds.indicator_labels
    )
    run_dir = args.models_dir / args.recipe
    per_indicator.to_csv(run_dir / "test_metrics.csv")
    print("\nTest metrics per indicator\n", per_indicator.round(3).to_string(), sep="")
    families = per_family_metrics(per_indicator).round(3).to_string()
    print("\nTest metrics per family\n", families, sep="")
    print("\nConstraints\n", constraint_violations(pred.indicators).to_string(), sep="")


if __name__ == "__main__":
    main()
