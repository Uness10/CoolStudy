from pathlib import Path

import torch

from coenergy.data import load_dataset
from coenergy.metrics import constraint_violations, per_family_metrics, per_indicator_metrics
from coenergy.models import MeanBaseline, MLPRegressor, TargetStats, TCNRegressor
from coenergy.training import (
    TrainConfig,
    family_loss,
    load_checkpoint,
    predict,
    save_checkpoint,
    split_indices,
    train,
)


def _stats(ds) -> TargetStats:
    return TargetStats.from_indicators(ds.indicators)


def test_split_is_a_partition() -> None:
    sp = split_indices(100, seed=1)
    allidx = torch.cat([sp.train, sp.val, sp.test]).sort().values
    assert torch.equal(allidx, torch.arange(100))
    assert (len(sp.train), len(sp.val), len(sp.test)) == (80, 10, 10)


def test_models_respect_physics(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    for model in (TCNRegressor(_stats(ds), channels=8, n_blocks=2), MLPRegressor(_stats(ds))):
        model.eval()
        out = model(ds.temperature, ds.excitation)
        assert out.indicators.shape == (60, 6)
        assert out.log_var is not None and out.log_var.shape == (60, 6)
        checks = constraint_violations(out.indicators)
        assert checks["max |HLC - sum(Hb)| / HLC"] < 1e-5
        assert checks["share tau_n < tau_inf < tau_b"] == 1.0


def test_head_starts_near_the_mean(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    stats = _stats(ds)
    model = TCNRegressor(stats, channels=8, n_blocks=2).eval()
    out = model(ds.temperature, ds.excitation).indicators.mean(dim=0)
    rel = (out - stats.mean).abs() / stats.mean
    assert rel.max() < 0.5


def test_loss_without_uncertainty_is_log_mse(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    pred = MeanBaseline(_stats(ds))(ds.temperature, ds.excitation)
    loss, parts = family_loss(pred, ds.indicators)
    assert loss.item() > 0 and set(parts) == {"HLC", "Hb", "CDT"}


def test_train_predict_checkpoint(batch_folder: Path, tmp_path: Path) -> None:
    ds = load_dataset(batch_folder)
    sp = split_indices(len(ds), fractions=(0.6, 0.2))
    kwargs = {"channels": 8, "n_blocks": 2}
    model = TCNRegressor(_stats(ds), **kwargs)
    history = train(model, ds, sp, TrainConfig(epochs=2, batch_size=16, log_every=0))
    assert list(history.index) == [1, 2]
    pred = predict(model, ds, sp.test)
    metrics = per_indicator_metrics(ds.indicators[sp.test], pred.indicators, ds.indicator_labels)
    assert per_family_metrics(metrics).shape == (3, 3)
    save_checkpoint(tmp_path / "m.pt", model, kwargs, _stats(ds), history)
    reloaded, hist = load_checkpoint(tmp_path / "m.pt")
    torch.testing.assert_close(predict(reloaded, ds, sp.test).indicators, pred.indicators)
    assert hist is not None and len(hist) == 2


def test_resume_after_interruption(batch_folder: Path, tmp_path: Path) -> None:
    ds = load_dataset(batch_folder)
    sp = split_indices(len(ds), fractions=(0.6, 0.2))
    kwargs = {"channels": 8, "n_blocks": 2, "hidden": 16}
    cfg = TrainConfig(epochs=3, batch_size=16, log_every=0, patience=10)
    # Uninterrupted reference run.
    torch.manual_seed(0)
    ref = TCNRegressor(_stats(ds), **kwargs)
    ref_hist = train(ref, ds, sp, cfg, checkpoint_dir=tmp_path / "ref")
    # Same run "interrupted" after epoch 2, then resumed.
    torch.manual_seed(0)
    part = TCNRegressor(_stats(ds), **kwargs)
    state_dir = tmp_path / "part"
    train(part, ds, sp, TrainConfig(**{**vars(cfg), "max_minutes": 0.0}), checkpoint_dir=state_dir)
    state = torch.load(state_dir / "last_state.pt", weights_only=False)
    assert state["epoch"] == 1 and state["finished"]
    state["finished"] = False
    torch.save(state, state_dir / "last_state.pt")
    torch.manual_seed(0)
    resumed = TCNRegressor(_stats(ds), **kwargs)
    hist = train(resumed, ds, sp, cfg, checkpoint_dir=state_dir)
    assert list(hist.index) == [1, 2, 3]
    torch.testing.assert_close(
        torch.tensor(hist["val_loss"].to_numpy()), torch.tensor(ref_hist["val_loss"].to_numpy())
    )


def test_fit_or_load_reloads(batch_folder: Path, tmp_path: Path) -> None:
    from coenergy.experiments import run_experiment, standard_split

    ds = load_dataset(batch_folder)
    sp, stats = standard_split(ds)
    model, hist = run_experiment("tcn-small", ds, sp, stats, models_dir=tmp_path)
    assert (tmp_path / "tcn-small" / "model.pt").exists()
    again, hist2 = run_experiment("tcn-small", ds, sp, stats, models_dir=tmp_path)
    torch.testing.assert_close(
        predict(again, ds, sp.test).indicators, predict(model, ds, sp.test).indicators
    )
    assert len(hist2) == len(hist)


def test_cli_small_run(batch_folder: Path, tmp_path: Path) -> None:
    from coenergy.cli import main

    main(
        ["mlp-small", "--data", str(batch_folder), "--models-dir", str(tmp_path), "--device", "cpu"]
    )
    assert (tmp_path / "mlp-small" / "test_metrics.csv").exists()
