from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from coenergy import eda  # noqa: E402
from coenergy.data import load_dataset  # noqa: E402


def test_tables(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder, round_decimals=None)
    assert eda.dataset_overview(ds).loc["temperature", "n_nan"] == 0
    assert set(eda.varying_solicitation_names(ds)) == {
        "max_power_wat",
        "prbs_min_duration_hours",
        "prbs_max_duration_hours",
    }
    assert "cv" in eda.indicator_summary(ds).columns
    checks = eda.physical_consistency(ds)
    assert checks["max relative residual"] < 1e-5
    assert eda.signal_features(ds).shape == (60, 7)


def test_rc_fit_recovers_synthetic_hlc(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder, round_decimals=None)
    fit = eda.fit_first_order_rc(ds)
    rel = np.abs(fit["rc_hlc"].to_numpy() - ds.hlc.numpy()) / ds.hlc.numpy()
    assert np.median(rel) < 0.05


def test_spearman_and_figures(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    ind = pd.DataFrame(ds.indicators.numpy(), columns=list(ds.indicator_labels))
    corr = eda.spearman_matrix(eda.signal_features(ds), ind)
    assert corr.shape == (7, 6)
    for fig in (
        eda.plot_examples(ds, [0, 1]),
        eda.plot_distributions(ind),
        eda.plot_correlation_heatmap(ind.corr()),
        eda.plot_pairs(ind),
        eda.plot_true_vs_estimate(ds.hlc.numpy(), ds.hlc.numpy(), "HLC"),
    ):
        assert fig.axes
    assert eda.normalized_step_response(ds).shape == (60, 5)
