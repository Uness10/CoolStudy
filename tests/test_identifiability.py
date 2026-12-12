from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from coenergy import identifiability as idf  # noqa: E402
from coenergy.data import load_dataset  # noqa: E402
from coenergy.models import Prediction  # noqa: E402

LABELS = ("HLC", "HLC_mit", "HLC_ext", "tau_b", "tau_n", "tau_inf")


def _fake(n: int = 3000, seed: int = 0) -> tuple[idf.TestErrors, pd.DataFrame]:
    """Predictions whose HLC error shrinks with power and CDT error with switches."""
    rng = np.random.default_rng(seed)
    protocol = pd.DataFrame(
        {
            "puissance_kw": rng.uniform(4, 8, n),
            "palier_min_h": rng.uniform(0, 2, n),
            "proba_marche": rng.uniform(0.4, 1, n),
        }
    )
    hb = rng.uniform(50, 150, (n, 2))
    tau = rng.uniform(50, 150, n)
    y = np.column_stack([hb.sum(1), hb, tau, 0.3 * tau, 0.9 * tau])
    scale = np.column_stack(
        [
            np.repeat((0.4 / protocol.puissance_kw.to_numpy())[:, None], 3, 1),
            np.repeat((0.05 + 0.1 * protocol.palier_min_h.to_numpy())[:, None], 3, 1),
        ]
    )
    pred = y * np.exp(scale * rng.standard_normal((n, 6)))
    log_var = np.log(scale**2)
    errors = idf.TestErrors.from_prediction(
        torch.tensor(y), Prediction(torch.tensor(pred), torch.tensor(log_var)), LABELS
    )
    return errors, protocol


def test_protocol_descriptors(batch_folder: Path) -> None:
    ds = load_dataset(batch_folder)
    df = idf.protocol_descriptors(
        ds.solicitation, ds.solicitation_names, ds.excitation, ds.temperature
    )
    assert len(df) == len(ds)
    assert df["puissance_kw"].between(4, 8).all()
    assert df["arret_final_h"].between(0, 8).all()
    u = torch.zeros(2, 240)
    u[0] = 5000
    u[1, :120] = 5000
    t = torch.zeros(2, 240)
    sol = torch.zeros(2, 3)
    names = list(idf.PROTOCOL_PARAMS)
    d = idf.protocol_descriptors(sol, names, u, t)
    assert d["echelon"].tolist() == [True, False]
    assert d["arret_final_h"].tolist() == pytest.approx([0.0, 4.0])
    assert d["n_commutations"].tolist() == [0, 1]


def test_tables_find_the_planted_effects() -> None:
    errors, protocol = _fake()
    binned = idf.binned_metrics(errors, protocol, "puissance_kw", n_bins=4)
    hlc = binned[binned.indicateur == "HLC"]["APE médiane (%)"].to_numpy()
    assert hlc[0] > hlc[-1]  # error decreases with power
    sens = idf.sensitivity_table(errors, protocol)
    assert sens.loc["HLC", "puissance_kw"] < -0.1
    assert sens.loc["tau_b", "palier_min_h"] > 0.1
    share = idf.explained_error_share(errors, protocol)
    assert share.loc["tau_b", "conjoint"] >= share.loc["tau_b", "palier_min_h"] - 1e-9
    summary = idf.effect_summary({"puissance_kw": binned})
    assert summary.loc[("HLC", "puissance_kw"), "pire / meilleur"] > 1


def test_cells_pareto_and_calibration() -> None:
    errors, protocol = _fake()
    cells = idf.protocol_cells(errors, protocol, n_bins=3, min_count=20)
    assert {"APE HLC (%)", "R2 CDT", "n"} <= set(cells.columns)
    front = idf.pareto_front(cells)
    assert 1 <= len(front) <= len(cells)
    assert front["APE CDT (%)"].is_monotonic_decreasing
    cal = idf.calibration_table(errors)
    assert cal["couverture 1 sigma (%)"].between(60, 76).all()  # calibrated by design
    sel = idf.selective_prediction(errors)
    assert (sel["20% gardés"] <= sel["100% gardés"]).all()


def test_save_and_reload(tmp_path: Path) -> None:
    errors, protocol = _fake(200)
    protocol["echelon"] = False
    path = idf.save_test_results(tmp_path / "r.csv.gz", errors, protocol)
    e2, p2 = idf.load_test_results(path)
    pd.testing.assert_frame_equal(e2.y_true, errors.y_true, rtol=1e-6)
    assert e2.sigma is not None and list(p2.columns) == list(protocol.columns)


def test_figures() -> None:
    errors, protocol = _fake()
    binned = {c: idf.binned_metrics(errors, protocol, c, n_bins=4) for c in protocol.columns}
    figs = [
        idf.plot_binned(binned),
        idf.plot_grid(errors, protocol, "palier_min_h", "proba_marche", n_bins=3),
        idf.plot_tradeoff(idf.protocol_cells(errors, protocol, n_bins=3, min_count=20)),
        idf.plot_reliability(errors),
        idf.plot_duration_curve(pd.DataFrame({"HLC": [0.1, 0.4]}, index=[4.0, 8.0])),
    ]
    assert all(f.axes for f in figs)


def test_truncate_and_duration_run(batch_folder: Path, tmp_path: Path) -> None:
    from coenergy.cli import main
    from coenergy.experiments import find_duration_runs

    ds = load_dataset(batch_folder)
    short = ds.truncate(4)
    assert short.n_timesteps == 120 and len(short) == len(ds)
    with pytest.raises(ValueError):
        ds.truncate(9)
    args = [
        "tcn-small",
        "--data",
        str(batch_folder),
        "--models-dir",
        str(tmp_path),
        "--device",
        "cpu",
    ]
    main([*args, "--hours", "4"])
    assert (tmp_path / "tcn-small-4h" / "model.pt").exists()
    assert list(find_duration_runs("tcn-small", tmp_path)) == [4.0]
    with pytest.raises(SystemExit):
        main(["mlp-small", "--data", str(batch_folder), "--hours", "4"])
