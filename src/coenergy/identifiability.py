"""Identifiability study: how the solicitation protocol drives the test errors.

The simulations draw the protocol (heating power, minimum PRBS step length,
probability of heating on) independently of the building, so any change of the
error with a protocol parameter is caused by the protocol itself. This module
turns the test-set predictions into tables and figures that answer three questions:

1. Which protocol parameters make each indicator easier or harder to estimate
   (:func:`binned_metrics`, :func:`sensitivity_table`, :func:`effect_summary`)?
2. Is there a trade-off between the HLC and the time constants
   (:func:`protocol_cells`, :func:`pareto_front`, :func:`plot_tradeoff`)?
3. Does the model know when it is unsure (:func:`calibration_table`,
   :func:`plot_reliability`)?
4. Which protocol is optimal for each family? This follows the optimal-excitation
   step of Nassif et al. (coEnergy preprint, SSRN 6928008, section 2.1.2): a
   k-nearest-neighbour surrogate of the RMSE over the protocol parameters
   (:class:`ProtocolSurrogate`), minimised for each family (:func:`optimal_protocols`).
   The surrogate is fitted on one half of the test set and the optimum is scored on
   the other half, so the reported gain is not inflated by the search.
5. Is minimising the RMSE enough to bound the worst errors? The preprint finds the
   RMSE and the 95th percentile of the absolute error linearly related (Fig. 13);
   :func:`rmse_p95_cells` and :func:`fit_rmse_p95` check this here.

Everything takes plain tensors or data frames, so the analysis can run on
predictions saved on another machine (:func:`save_test_results`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from scipy import optimize, stats
from scipy.spatial import cKDTree

from coenergy.config import TIME_STEP_MINUTES
from coenergy.models import FAMILIES, Prediction

#: Protocol parameters actually varied in the dataset, with readable names.
PROTOCOL_PARAMS: dict[str, str] = {
    "max_power_wat": "puissance_kw",
    "prbs_min_duration_hours": "palier_min_h",
    "prbs_probability_on": "proba_marche",
}

#: Axis labels of the protocol descriptors.
PROTOCOL_LABELS: dict[str, str] = {
    "puissance_kw": "puissance de chauffe (kW)",
    "palier_min_h": "durée minimale d'un palier (h)",
    "proba_marche": "probabilité de marche",
    "taux_marche": "taux de marche réalisé",
    "n_commutations": "nombre de commutations",
    "energie_kwh": "énergie injectée (kWh)",
    "arret_final_h": "arrêt en fin d'essai (h)",
    "delta_t": "hausse de T_int (K)",
}

#: Fixed colour of each indicator family (categorical, never cycled).
FAMILY_COLORS: dict[str, str] = {"HLC": "tab:blue", "Hb": "tab:orange", "CDT": "tab:green"}

_FAMILY_OF = {i: f for f, idx in FAMILIES.items() for i in idx}


# --------------------------------------------------------------------------- inputs


def protocol_descriptors(
    solicitation: torch.Tensor,
    solicitation_names: Sequence[str],
    excitation: torch.Tensor,
    temperature: torch.Tensor,
    dt_hours: float = TIME_STEP_MINUTES / 60,
) -> pd.DataFrame:
    """Describe the protocol of each simulation.

    Columns:
        * the three varied parameters (:data:`PROTOCOL_PARAMS`), power in kW;
        * ``taux_marche``: share of time with heating on (realised duty cycle);
        * ``n_commutations``: number of on/off switches;
        * ``energie_kwh``: injected energy;
        * ``arret_final_h``: length of the heating-off period that ends the test,
          i.e. the free decay observed at the end (0 if heating is on at the end);
        * ``delta_t``: final minus initial indoor temperature (size of the signal);
        * ``echelon``: heating on for the whole test (a single step).

    Args:
        solicitation: ``(N, P)`` raw solicitation parameters.
        solicitation_names: Names of the ``P`` columns.
        excitation: ``(N, T)`` heating power ``U(t)`` in W.
        temperature: ``(N, T)`` indoor temperature in degC.
        dt_hours: Sampling step.
    """
    names = list(solicitation_names)
    sol = solicitation.double()
    df = pd.DataFrame(
        {new: sol[:, names.index(old)].numpy() for old, new in PROTOCOL_PARAMS.items()}
    )
    df["puissance_kw"] /= 1000
    u = excitation.double()
    on = u > 0
    n_steps = on.shape[1]
    # Last time step with heating on (-1 if never on): the free decay follows it.
    steps = torch.arange(n_steps).expand_as(on)
    last_on = torch.where(on, steps, torch.full_like(steps, -1)).amax(dim=1)
    df["taux_marche"] = on.double().mean(dim=1).numpy()
    df["n_commutations"] = (on[:, 1:] != on[:, :-1]).sum(dim=1).numpy()
    df["energie_kwh"] = (u.sum(dim=1) * dt_hours / 1000).numpy()
    df["arret_final_h"] = ((n_steps - 1 - last_on) * dt_hours).numpy()
    t = temperature.double()
    df["delta_t"] = (t[:, -1] - t[:, 0]).numpy()
    df["echelon"] = on.all(dim=1).numpy()
    return df


@dataclass(frozen=True)
class TestErrors:
    """True and predicted indicators of the test set, with the predicted uncertainty.

    Attributes:
        y_true: ``(N, 6)`` true indicators, one column per indicator.
        y_pred: ``(N, 6)`` predictions, same columns.
        sigma: ``(N, 6)`` predicted standard deviation of ``log(indicator)``
            (roughly a relative standard deviation), or ``None``.
    """

    y_true: pd.DataFrame
    y_pred: pd.DataFrame
    sigma: pd.DataFrame | None = None

    @classmethod
    def from_prediction(
        cls, y_true: torch.Tensor, prediction: Prediction, labels: Sequence[str]
    ) -> TestErrors:
        """Build from the output of :func:`coenergy.training.predict`."""
        cols = list(labels)
        sigma = None
        if prediction.log_var is not None:
            sigma = pd.DataFrame((0.5 * prediction.log_var.double()).exp().numpy(), columns=cols)
        return cls(
            pd.DataFrame(y_true.double().numpy(), columns=cols),
            pd.DataFrame(prediction.indicators.double().numpy(), columns=cols),
            sigma,
        )

    @property
    def labels(self) -> list[str]:
        """Indicator names."""
        return list(self.y_true.columns)

    @property
    def log_error(self) -> pd.DataFrame:
        """Signed error in log space, ``log(pred / true)`` (about a relative error)."""
        return np.log(self.y_pred / self.y_true)

    @property
    def ape(self) -> pd.DataFrame:
        """Absolute percentage error, in %."""
        return 100 * (self.y_pred - self.y_true).abs() / self.y_true

    def family_ape(self) -> pd.DataFrame:
        """Absolute percentage error averaged within each family (HLC, Hb, CDT)."""
        ape = self.ape
        return pd.DataFrame({f: ape.iloc[:, list(idx)].mean(axis=1) for f, idx in FAMILIES.items()})

    def subset(self, mask: np.ndarray | pd.Series) -> TestErrors:
        """Keep the rows selected by a boolean mask."""
        m = np.asarray(mask, dtype=bool)

        def pick(df: pd.DataFrame | None) -> pd.DataFrame | None:
            return None if df is None else df[m].reset_index(drop=True)

        return TestErrors(pick(self.y_true), pick(self.y_pred), pick(self.sigma))


def save_test_results(path: str | Path, errors: TestErrors, protocol: pd.DataFrame) -> Path:
    """Write predictions, uncertainties and protocol to one compressed CSV file.

    The file (a few MB for the 100 000 test simulations) is enough to redo the
    whole identifiability analysis without the dataset or a GPU.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = {"true": errors.y_true, "pred": errors.y_pred}
    if errors.sigma is not None:
        parts["sigma"] = errors.sigma
    frames = [df.add_prefix(f"{k}__") for k, df in parts.items()]
    out = pd.concat([*frames, protocol.add_prefix("proto__")], axis=1)
    out.to_csv(path, index=False, float_format="%.7g", compression="gzip")
    return path


def load_test_results(path: str | Path) -> tuple[TestErrors, pd.DataFrame]:
    """Read a file written by :func:`save_test_results`."""
    df = pd.read_csv(path, compression="gzip")

    def block(prefix: str) -> pd.DataFrame | None:
        cols = [c for c in df.columns if c.startswith(f"{prefix}__")]
        if not cols:
            return None
        return df[cols].rename(columns=lambda c: c.split("__", 1)[1])

    protocol = block("proto")
    assert protocol is not None
    protocol["echelon"] = protocol["echelon"].astype(bool)
    true, pred = block("true"), block("pred")
    assert true is not None and pred is not None
    return TestErrors(true, pred, block("sigma")), protocol


# --------------------------------------------------------------------------- tables


def _bins(values: pd.Series, n_bins: int, quantiles: bool) -> pd.Series:
    """Categorical bins of ``values`` (same index): equal width, equal count or exact values."""
    if values.nunique() <= n_bins:
        return pd.Series(pd.Categorical(values), index=values.index)
    if quantiles:
        return pd.qcut(values, n_bins, duplicates="drop")
    return pd.cut(values, n_bins)


def _r2(true: np.ndarray, pred: np.ndarray) -> float:
    ss_tot = ((true - true.mean()) ** 2).sum()
    return float(1 - ((pred - true) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")


def binned_metrics(
    errors: TestErrors,
    protocol: pd.DataFrame,
    by: str,
    n_bins: int = 6,
    quantiles: bool = False,
) -> pd.DataFrame:
    """Metrics of each indicator within bins of one protocol descriptor.

    Since the protocol is independent of the building, every bin holds the same
    population of buildings, and R2 values of different bins are comparable.

    Args:
        errors: Test predictions.
        protocol: Output of :func:`protocol_descriptors` (same rows).
        by: Descriptor to bin.
        n_bins: Number of bins (equal width, or equal count if ``quantiles``).
        quantiles: Use quantile bins (for skewed descriptors such as switch counts).

    Returns:
        Long table, one row per (bin, indicator): bin centre, median and p90 APE,
        R2, bias of the log error, median predicted sigma (in %) and count.
    """
    bins = _bins(protocol[by], n_bins, quantiles)
    ape, logerr = errors.ape, errors.log_error
    rows = []
    for interval, idx in protocol.groupby(bins, observed=True).groups.items():
        centre = interval.mid if isinstance(interval, pd.Interval) else float(interval)
        for label in errors.labels:
            a = ape.loc[idx, label]
            row = {
                by: centre,
                "indicateur": label,
                "famille": _FAMILY_OF[errors.labels.index(label)],
                "APE médiane (%)": a.median(),
                "APE p90 (%)": a.quantile(0.9),
                "R2": _r2(
                    errors.y_true.loc[idx, label].to_numpy(),
                    errors.y_pred.loc[idx, label].to_numpy(),
                ),
                "biais log (%)": 100 * logerr.loc[idx, label].mean(),
                "n": len(idx),
            }
            if errors.sigma is not None:
                row["sigma prédit médian (%)"] = 100 * errors.sigma.loc[idx, label].median()
            rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(
    errors: TestErrors, protocol: pd.DataFrame, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Spearman correlation between each descriptor and the absolute log error.

    Positive: the error grows with the descriptor. With 100 000 test simulations,
    any value beyond about 0.01 in absolute value is statistically significant;
    what matters is the size.
    """
    columns = list(columns or PROTOCOL_PARAMS.values())
    abs_err = errors.log_error.abs()
    out = pd.DataFrame(index=errors.labels, columns=columns, dtype=float)
    for c in columns:
        x = protocol[c].astype(float).to_numpy()
        for label in errors.labels:
            out.loc[label, c] = stats.spearmanr(x, abs_err[label].to_numpy()).statistic
    return out


def explained_error_share(
    errors: TestErrors,
    protocol: pd.DataFrame,
    columns: Sequence[str] | None = None,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Share of the squared log error explained by the protocol (correlation ratio).

    For each descriptor alone, then for all of them jointly (a grid of
    ``n_bins ** len(columns)`` cells), computes ``eta^2 = Var(E[e^2 | cell]) / Var(e^2)``
    with ``e`` the log error. A small value means the error comes mostly from the
    building itself (and the model), not from the protocol.
    """
    columns = list(columns or PROTOCOL_PARAMS.values())
    sq = errors.log_error.pow(2)
    keys = {c: _bins(protocol[c], n_bins, False).cat.codes.to_numpy() for c in columns}

    def eta2(group: np.ndarray, values: pd.Series) -> float:
        means = values.groupby(group).transform("mean")
        return float(means.var() / values.var())

    out = {}
    for c in columns:
        out[c] = {label: eta2(keys[c], sq[label]) for label in errors.labels}
    joint = np.zeros(len(protocol), dtype=np.int64)
    for c in columns:
        joint = joint * (n_bins + 1) + keys[c]
    out["conjoint"] = {label: eta2(joint, sq[label]) for label in errors.labels}
    return pd.DataFrame(out)


def effect_summary(binned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Best and worst bin of each descriptor, per indicator.

    Args:
        binned: ``{descriptor: binned_metrics(...)}``.

    Returns:
        One row per (indicator, descriptor): median APE in the best and worst
        bin, their ratio, and the descriptor value of the best bin.
    """
    rows = []
    for by, table in binned.items():
        for label, g in table.groupby("indicateur", sort=False):
            best = g.loc[g["APE médiane (%)"].idxmin()]
            worst = g.loc[g["APE médiane (%)"].idxmax()]
            rows.append(
                {
                    "indicateur": label,
                    "paramètre": by,
                    "meilleure valeur": best[by],
                    "APE méd. meilleur bin (%)": best["APE médiane (%)"],
                    "APE méd. pire bin (%)": worst["APE médiane (%)"],
                    "pire / meilleur": worst["APE médiane (%)"] / best["APE médiane (%)"],
                }
            )
    return pd.DataFrame(rows).set_index(["indicateur", "paramètre"])


def protocol_cells(
    errors: TestErrors,
    protocol: pd.DataFrame,
    columns: Sequence[str] | None = None,
    n_bins: int = 4,
    min_count: int = 200,
) -> pd.DataFrame:
    """Family metrics on a grid of protocols (one cell per combination of bins).

    Each cell is a family of similar protocols applied to the whole population of
    buildings; comparing cells shows which protocol suits which indicator.

    Returns:
        One row per cell with at least ``min_count`` simulations: the bin centre of
        each descriptor, the count, and per family the median APE and the mean R2
        of its indicators.
    """
    columns = list(columns or PROTOCOL_PARAMS.values())
    bins = [_bins(protocol[c], n_bins, quantiles=False) for c in columns]
    fam_ape = errors.family_ape()
    rows = []
    for key, idx in protocol.groupby(bins, observed=True).groups.items():
        if len(idx) < min_count:
            continue
        row: dict[str, float] = {
            c: (k.mid if isinstance(k, pd.Interval) else float(k))
            for c, k in zip(columns, key, strict=True)
        }
        row["n"] = len(idx)
        for f, cols in FAMILIES.items():
            row[f"APE {f} (%)"] = fam_ape.loc[idx, f].median()
            r2 = [
                _r2(
                    errors.y_true.loc[idx].iloc[:, i].to_numpy(),
                    errors.y_pred.loc[idx].iloc[:, i].to_numpy(),
                )
                for i in cols
            ]
            row[f"R2 {f}"] = float(np.mean(r2))
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_front(
    cells: pd.DataFrame, x: str = "APE HLC (%)", y: str = "APE CDT (%)"
) -> pd.DataFrame:
    """Cells not dominated on two criteria to minimise (sorted along ``x``)."""
    ordered = cells.sort_values([x, y])
    best_y, keep = np.inf, []
    for i, value in zip(ordered.index, ordered[y], strict=True):
        if value < best_y:
            keep.append(i)
            best_y = value
    return ordered.loc[keep]


def rmse_p95_cells(
    errors: TestErrors,
    protocol: pd.DataFrame,
    columns: Sequence[str] | None = None,
    n_bins: int = 4,
    min_count: int = 200,
) -> pd.DataFrame:
    """RMSE and 95th percentile of the absolute error per protocol cell and indicator.

    Same cells as :func:`protocol_cells`. Errors are in physical units (W/K, h).

    Returns:
        Long table, one row per (cell, indicator): ``indicateur``, ``famille``,
        ``RMSE``, ``|e| p95`` and ``n``.
    """
    columns = list(columns or PROTOCOL_PARAMS.values())
    bins = [_bins(protocol[c], n_bins, quantiles=False) for c in columns]
    err = errors.y_pred - errors.y_true
    rows = []
    for _, idx in protocol.groupby(bins, observed=True).groups.items():
        if len(idx) < min_count:
            continue
        e = err.loc[idx]
        for i, label in enumerate(errors.labels):
            rows.append(
                {
                    "indicateur": label,
                    "famille": _FAMILY_OF[i],
                    "RMSE": float(np.sqrt((e[label] ** 2).mean())),
                    "|e| p95": float(e[label].abs().quantile(0.95)),
                    "n": len(idx),
                }
            )
    return pd.DataFrame(rows)


def fit_rmse_p95(cells: pd.DataFrame) -> pd.DataFrame:
    """Linear fit ``|e| p95 = a * RMSE + b`` across cells, per indicator.

    A tight line (Pearson r close to 1) means that lowering the RMSE lowers the
    worst errors in proportion, which justifies the RMSE as the objective of the
    protocol choice (Nassif et al., Fig. 13). For Gaussian errors ``a`` is about 1.96.
    """
    rows = {}
    for label, g in cells.groupby("indicateur", sort=False):
        fit = stats.linregress(g["RMSE"], g["|e| p95"])
        rows[label] = {
            "pente a": fit.slope,
            "ordonnée b": fit.intercept,
            "r de Pearson": fit.rvalue,
            "cases": len(g),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------- optimal protocol

#: Targets of the surrogate: one per indicator (RMSE in physical units) and one per
#: family (RMS of the relative error, in %, pooled over the family's indicators).
FAMILY_TARGETS: tuple[str, ...] = tuple(f"famille {f}" for f in FAMILIES)


def _squared_errors(errors: TestErrors) -> pd.DataFrame:
    """Per-simulation squared errors: physical per indicator, relative (%^2) per family."""
    sq = (errors.y_pred - errors.y_true) ** 2
    log_sq = (100 * errors.log_error) ** 2
    for f, idx in FAMILIES.items():
        sq[f"famille {f}"] = log_sq.iloc[:, list(idx)].mean(axis=1)
    return sq


@dataclass
class ProtocolSurrogate:
    """k-nearest-neighbour surrogate of the RMSE over the protocol parameters.

    For a candidate protocol ``theta`` it finds the ``k`` test simulations whose
    protocol is closest (parameters scaled to [0, 1] over their observed range) and
    returns the root mean squared error over them, as in Nassif et al. (section
    2.1.2, equation for RMSE(theta)). Because the protocol is drawn independently
    of the building, every neighbourhood holds the same population of buildings,
    so the surrogate measures the effect of the protocol alone.

    Build it with :meth:`fit`.

    Attributes:
        params: Protocol parameters, in order (columns of ``theta``).
        low: Lower bound of each parameter (observed minimum).
        high: Upper bound of each parameter (observed maximum).
        k: Number of neighbours.
        squared: Per-simulation squared errors, one column per target.
        tree: KD-tree of the scaled protocols.
    """

    params: list[str]
    low: np.ndarray
    high: np.ndarray
    k: int
    squared: pd.DataFrame
    tree: cKDTree

    @classmethod
    def fit(
        cls,
        errors: TestErrors,
        protocol: pd.DataFrame,
        params: Sequence[str] | None = None,
        k: int = 500,
    ) -> ProtocolSurrogate:
        """Index the protocols of ``errors``.

        Args:
            errors: Test predictions.
            protocol: Protocol descriptors (same rows).
            params: Parameters spanning the search space (default: the three varied
                in the dataset).
            k: Neighbours per estimate. With ``k = 500`` the relative standard error
                of an RMSE is about ``1 / sqrt(2k)``, i.e. 3 %.
        """
        params = list(params or PROTOCOL_PARAMS.values())
        x = protocol[params].to_numpy(dtype=float)
        low, high = x.min(axis=0), x.max(axis=0)
        scaled = (x - low) / np.where(high > low, high - low, 1.0)
        squared = _squared_errors(errors).reset_index(drop=True)
        return cls(params, low, high, min(k, len(x)), squared, cKDTree(scaled))

    @property
    def targets(self) -> list[str]:
        """Names of the quantities whose RMSE the surrogate predicts."""
        return list(self.squared.columns)

    def rmse(self, theta: np.ndarray | Sequence[float]) -> pd.DataFrame:
        """Surrogate RMSE of every target at the protocols ``theta`` (``(M, P)`` or ``(P,)``)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        scaled = (theta - self.low) / np.where(self.high > self.low, self.high - self.low, 1.0)
        _, idx = self.tree.query(scaled, k=self.k)
        values = self.squared.to_numpy()[np.atleast_2d(idx)]  # (M, k, targets)
        return pd.DataFrame(np.sqrt(values.mean(axis=1)), columns=self.targets)

    def grid(self, n: int = 21) -> np.ndarray:
        """Regular grid of ``n`` points per parameter over the search box, ``(n**P, P)``."""
        axes = [np.linspace(lo, hi, n) for lo, hi in zip(self.low, self.high, strict=True)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))

    def minimise(self, target: str, n_grid: int = 21) -> np.ndarray:
        """Protocol that minimises the surrogate RMSE of ``target``.

        The preprint uses Bayesian optimisation over many excitation parameters.
        With three parameters a dense grid already covers the space; a bounded
        Nelder-Mead search started from the best grid point then refines it.
        """
        grid = self.grid(n_grid)
        values = self.rmse(grid)[target].to_numpy()
        start = grid[int(np.argmin(values))]
        bounds = list(zip(self.low, self.high, strict=True))
        res = optimize.minimize(
            lambda th: float(self.rmse(th)[target].iloc[0]),
            start,
            method="Nelder-Mead",
            bounds=bounds,
            options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 400},
        )
        best = res.x if res.fun <= values.min() else start
        return np.clip(best, self.low, self.high)


def optimal_protocols(
    errors: TestErrors,
    protocol: pd.DataFrame,
    targets: Sequence[str] = ("HLC", *FAMILY_TARGETS),
    params: Sequence[str] | None = None,
    k: int = 500,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optimal protocol per target, with an honest estimate of its gain.

    The test set is split in two random halves: the surrogate of half A chooses
    the protocol ``theta*`` of each target, and the surrogate of half B (other
    buildings, other protocols) scores it. Choosing and scoring on the same data
    would flatter the optimum, since the minimum of a noisy curve is biased low.

    Args:
        errors: Test predictions.
        protocol: Protocol descriptors (same rows).
        targets: Targets to optimise (see :attr:`ProtocolSurrogate.targets`).
        params: Protocol parameters to search over.
        k: Neighbours of the surrogate.
        seed: Seed of the split into halves.

    Returns:
        * one row per target: ``theta*``, the RMSE at ``theta*`` on half B, the RMSE
          of the whole half B (a protocol drawn at random, as in the dataset) and
          the relative gain;
        * the trade-off matrix: RMSE on half B of every family target (columns) at
          the optimum of every target (rows).
    """
    # A seed sequence of its own, so the halves never repeat another draw seeded
    # with the same integer (such as the one that generated the protocols).
    rng = np.random.default_rng([seed, 0x5EED])
    in_a = rng.random(len(protocol)) < 0.5
    sur_a = ProtocolSurrogate.fit(errors.subset(in_a), protocol[in_a], params, k)
    sur_b = ProtocolSurrogate.fit(errors.subset(~in_a), protocol[~in_a], params, k)
    random_b = np.sqrt(sur_b.squared.mean())
    rows, trade = {}, {}
    for target in targets:
        theta = sur_a.minimise(target)
        at_b = sur_b.rmse(theta).iloc[0]
        rows[target] = {
            **dict(zip(sur_a.params, theta, strict=True)),
            "RMSE theta* (B)": at_b[target],
            "RMSE protocole aléatoire (B)": random_b[target],
            "gain (%)": 100 * (1 - at_b[target] / random_b[target]),
        }
        trade[target] = at_b[list(FAMILY_TARGETS)]
    trade_df = pd.DataFrame(trade).T.rename_axis("optimum de")
    trade_df.loc["protocole aléatoire"] = random_b[list(FAMILY_TARGETS)]
    return pd.DataFrame(rows).T, trade_df


def optimum_stability(
    errors: TestErrors,
    protocol: pd.DataFrame,
    targets: Sequence[str] = ("HLC", *FAMILY_TARGETS),
    seeds: Sequence[int] = tuple(range(8)),
    params: Sequence[str] | None = None,
    k: int = 500,
) -> pd.DataFrame:
    """Repeat :func:`optimal_protocols` over several random splits into halves.

    A flat error landscape gives an optimum that moves from one split to the next
    even if its gain stays similar. The spread of ``theta*`` over the seeds tells
    which parameters are really pinned down by the data and which are not.

    Returns:
        Long table, one row per (seed, target): ``theta*``, the RMSE values and
        the gain of :func:`optimal_protocols`.
    """
    rows = []
    for seed in seeds:
        table, _ = optimal_protocols(errors, protocol, targets, params, k, seed)
        for target, row in table.iterrows():
            rows.append({"graine": seed, "cible": target, **row.to_dict()})
    return pd.DataFrame(rows)


def calibration_table(errors: TestErrors) -> pd.DataFrame:
    """Quality of the predicted uncertainty, per indicator.

    Columns:
        * ``sigma médian (%)``: typical predicted relative uncertainty;
        * ``erreur RMS log (%)``: actual spread of the log error;
        * ``couverture 1 sigma / 2 sigma (%)``: share of true values inside the
          predicted intervals (68.3 % and 95.4 % if calibrated);
        * ``Spearman(sigma, |erreur|)``: does a larger predicted sigma flag a
          larger error (ranking quality, 0 = useless)?
    """
    if errors.sigma is None:
        raise ValueError("these predictions carry no uncertainty")
    z = errors.log_error / errors.sigma
    rows = {}
    for label in errors.labels:
        e, s = errors.log_error[label], errors.sigma[label]
        rows[label] = {
            "sigma médian (%)": 100 * s.median(),
            "erreur RMS log (%)": 100 * np.sqrt((e**2).mean()),
            "couverture 1 sigma (%)": 100 * (z[label].abs() <= 1).mean(),
            "couverture 2 sigma (%)": 100 * (z[label].abs() <= 2).mean(),
            "Spearman(sigma, |erreur|)": stats.spearmanr(s, e.abs()).statistic,
        }
    return pd.DataFrame(rows).T


def selective_prediction(
    errors: TestErrors, keep: Sequence[float] = (1.0, 0.8, 0.5, 0.2)
) -> pd.DataFrame:
    """Median APE when only the tests with the lowest predicted sigma are kept.

    Shows how useful the uncertainty is in practice: a measurement flagged as
    uncertain can be repeated or extended.
    """
    if errors.sigma is None:
        raise ValueError("these predictions carry no uncertainty")
    ape = errors.ape
    out = {}
    for frac in keep:
        col = {}
        for label in errors.labels:
            s = errors.sigma[label]
            mask = s <= s.quantile(frac)
            col[label] = ape.loc[mask, label].median()
        out[f"{frac:.0%} gardés"] = col
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- figures


def plot_binned(
    binned: dict[str, pd.DataFrame], metric: str = "APE médiane (%)", ncols: int = 3
) -> Figure:
    """One panel per descriptor: metric of each indicator against the bin centre.

    Indicators of the same family share a colour; the second and third members of
    a family use dashed and dotted lines.
    """
    n = len(binned)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    styles = ["-", "--", ":"]
    for ax, (by, table) in zip(axes.flat, binned.items(), strict=False):
        rank: dict[str, int] = {}
        for label, g in table.groupby("indicateur", sort=False):
            fam = g["famille"].iloc[0]
            k = rank.get(fam, 0)
            rank[fam] = k + 1
            ax.plot(
                g[by],
                g[metric],
                styles[k],
                marker="o",
                ms=4,
                lw=2,
                color=FAMILY_COLORS[fam],
                label=label,
            )
        ax.set_xlabel(PROTOCOL_LABELS.get(by, by))
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, ncols=2)
    fig.tight_layout()
    return fig


def plot_grid(
    errors: TestErrors,
    protocol: pd.DataFrame,
    x: str,
    y: str,
    n_bins: int = 5,
    metric: str = "R2",
) -> Figure:
    """Heatmap of a family metric over two descriptors, one panel per family.

    Args:
        errors: Test predictions.
        protocol: Protocol descriptors (same rows).
        x: Descriptor on the horizontal axis.
        y: Descriptor on the vertical axis.
        n_bins: Bins per descriptor.
        metric: ``"R2"`` (mean R2 of the family, higher is better) or ``"APE"``
            (median family APE in %, lower is better).
    """
    cells = protocol_cells(errors, protocol, [x, y], n_bins=n_bins, min_count=50)
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(4.4 * len(FAMILIES), 3.6))
    for ax, family in zip(axes, FAMILIES, strict=True):
        col = f"R2 {family}" if metric == "R2" else f"APE {family} (%)"
        grid = cells.pivot(index=y, columns=x, values=col).sort_index(ascending=False)
        cmap = "Blues" if metric == "R2" else "Blues_r"
        im = ax.imshow(grid.to_numpy(), cmap=cmap, aspect="auto")
        ax.set_xticks(range(grid.shape[1]), [f"{v:.2g}" for v in grid.columns])
        ax.set_yticks(range(grid.shape[0]), [f"{v:.2g}" for v in grid.index])
        values = grid.to_numpy()
        mid = np.nanmean(values)
        for (r, c), v in np.ndenumerate(values):
            if np.isfinite(v):
                dark = (v > mid) == (metric == "R2")
                ax.text(
                    c,
                    r,
                    f"{v:.2f}" if metric == "R2" else f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if dark else "black",
                )
        ax.set_xlabel(PROTOCOL_LABELS.get(x, x))
        ax.set_ylabel(PROTOCOL_LABELS.get(y, y))
        ax.set_title(f"{family} : {'R² moyen' if metric == 'R2' else 'APE médiane (%)'}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_tradeoff(
    cells: pd.DataFrame,
    x: str = "R2 HLC",
    y: str = "R2 CDT",
    color: str = "proba_marche",
    higher_is_better: bool = True,
) -> Figure:
    """Scatter of protocol cells on two family scores, Pareto front highlighted."""
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    sc = ax.scatter(
        cells[x], cells[y], c=cells[color], cmap="Blues", s=40, edgecolors="white", linewidths=1.5
    )
    sign = -1 if higher_is_better else 1
    flipped = cells.assign(**{x: sign * cells[x], y: sign * cells[y]})
    front = cells.loc[pareto_front(flipped, x, y).index].sort_values(x)
    ax.plot(front[x], front[y], "-", color="0.25", lw=1.5, label="front de Pareto")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fig.colorbar(sc, ax=ax, label=PROTOCOL_LABELS.get(color, color))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_reliability(errors: TestErrors, n_bins: int = 10) -> Figure:
    """Predicted sigma against the observed RMS log error, per decile of sigma.

    Points on the diagonal mean a calibrated uncertainty; a rising curve means
    the predicted sigma ranks the tests by reliability.
    """
    if errors.sigma is None:
        raise ValueError("these predictions carry no uncertainty")
    fig, ax = plt.subplots(figsize=(5, 4.4))
    styles = ["-", "--", ":"]
    rank: dict[str, int] = {}
    hi = 0.0
    for i, label in enumerate(errors.labels):
        fam = _FAMILY_OF[i]
        k = rank.get(fam, 0)
        rank[fam] = k + 1
        s, e = errors.sigma[label], errors.log_error[label]
        groups = pd.qcut(s, n_bins, duplicates="drop")
        pred = 100 * s.groupby(groups, observed=True).median()
        obs = 100 * np.sqrt((e**2).groupby(groups, observed=True).mean())
        ax.plot(pred, obs, styles[k], marker="o", ms=4, lw=2, color=FAMILY_COLORS[fam], label=label)
        hi = max(hi, pred.max(), obs.max())
    ax.plot([0, hi], [0, hi], color="0.5", lw=1, label="calibration parfaite")
    ax.set_xlabel("sigma prédit (%, médiane du décile)")
    ax.set_ylabel("erreur RMS observée (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_surrogate_profiles(
    surrogate: ProtocolSurrogate,
    theta: np.ndarray | Sequence[float],
    targets: Sequence[str] = FAMILY_TARGETS,
    n: int = 41,
) -> Figure:
    """Surrogate RMSE along each parameter, the others fixed at ``theta``.

    The counterpart of the sensitivity plots of Nassif et al. (Fig. 6 and 7): a
    flat profile means the parameter hardly matters around the optimum.
    """
    theta = np.asarray(theta, dtype=float)
    n_params = len(surrogate.params)
    fig, axes = plt.subplots(1, n_params, figsize=(4.2 * n_params, 3.2), squeeze=False)
    for j, (ax, name) in enumerate(zip(axes[0], surrogate.params, strict=True)):
        sweep = np.repeat(theta[None, :], n, axis=0)
        sweep[:, j] = np.linspace(surrogate.low[j], surrogate.high[j], n)
        values = surrogate.rmse(sweep)
        for target in targets:
            family = target.removeprefix("famille ")
            ax.plot(
                sweep[:, j], values[target], lw=2, color=FAMILY_COLORS.get(family), label=target
            )
        ax.axvline(theta[j], color="0.5", lw=1, ls="--")
        ax.set_xlabel(PROTOCOL_LABELS.get(name, name))
        ax.set_ylabel("RMSE relative (%)" if all(t in FAMILY_TARGETS for t in targets) else "RMSE")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_rmse_p95(cells: pd.DataFrame, indicators: Sequence[str] | None = None) -> Figure:
    """95th percentile of the absolute error against the RMSE, one point per protocol cell."""
    labels = list(indicators or cells["indicateur"].unique())
    fig, axes = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.2), squeeze=False)
    fits = fit_rmse_p95(cells)
    for ax, label in zip(axes[0], labels, strict=True):
        g = cells[cells["indicateur"] == label]
        color = FAMILY_COLORS[g["famille"].iloc[0]]
        ax.scatter(g["RMSE"], g["|e| p95"], s=18, color=color, edgecolors="white", linewidths=1)
        x = np.linspace(g["RMSE"].min(), g["RMSE"].max(), 2)
        a, b, r = fits.loc[label, ["pente a", "ordonnée b", "r de Pearson"]]
        ax.plot(x, a * x + b, color="0.3", lw=1)
        ax.set_title(f"{label} (r = {r:.2f})")
        ax.set_xlabel("RMSE")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("|erreur| p95")
    fig.tight_layout()
    return fig


def plot_duration_curve(table: pd.DataFrame, metric: str = "R2") -> Figure:
    """Family metric against the test duration (output of the truncation study).

    Args:
        table: Index = duration in hours, columns = families, values = metric.
        metric: Name of the metric, for the axis label.
    """
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for family in table.columns:
        ax.plot(
            table.index,
            table[family],
            "-o",
            lw=2,
            ms=6,
            color=FAMILY_COLORS.get(family, "0.3"),
            label=family,
        )
    ax.set_xlabel("durée de l'essai vue par le modèle (h)")
    ax.set_ylabel(metric)
    ax.set_xticks(table.index)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
