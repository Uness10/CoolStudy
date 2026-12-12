"""Exploratory data analysis: statistics, physical sanity checks and figures.

Every function takes a :class:`~coenergy.data.ThermalDataset` (usually a random
sample of it) and returns either a :class:`pandas.DataFrame` or a matplotlib
:class:`~matplotlib.figure.Figure`, so the notebook stays a thin layer of calls.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from coenergy.config import TIME_STEP_MINUTES
from coenergy.data import ThermalDataset

# --------------------------------------------------------------------------- tables


def dataset_overview(ds: ThermalDataset) -> pd.DataFrame:
    """Shape, range and missing values of every tensor in the dataset."""
    rows = []
    for name in ("temperature", "excitation", "indicators", "solicitation"):
        t: torch.Tensor = getattr(ds, name)
        rows.append(
            {
                "tensor": name,
                "shape": tuple(t.shape),
                "dtype": str(t.dtype).replace("torch.", ""),
                "min": t.min().item(),
                "max": t.max().item(),
                "n_nan": int(torch.isnan(t).sum()),
                "n_inf": int(torch.isinf(t).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("tensor")


def solicitation_summary(ds: ThermalDataset) -> pd.DataFrame:
    """Describe each solicitation parameter and flag the constant ones."""
    df = pd.DataFrame(ds.solicitation.double().numpy(), columns=list(ds.solicitation_names))
    summary = df.describe().T[["mean", "std", "min", "max"]]
    summary["n_unique"] = df.nunique()
    summary["is_constant"] = summary["n_unique"] == 1
    return summary


def varying_solicitation_names(ds: ThermalDataset) -> list[str]:
    """Names of the solicitation parameters that actually vary in ``ds``."""
    summary = solicitation_summary(ds)
    return summary.index[~summary["is_constant"]].tolist()


def indicator_summary(ds: ThermalDataset) -> pd.DataFrame:
    """Distribution statistics of the target indicators (W/K and hours)."""
    df = pd.DataFrame(ds.indicators.double().numpy(), columns=list(ds.indicator_labels))
    summary = df.describe(percentiles=[0.01, 0.5, 0.99]).T
    summary["cv"] = summary["std"] / summary["mean"]
    return summary


def physical_consistency(ds: ThermalDataset) -> pd.Series:
    """Check the physical constraints that a model should preserve.

    * ``HLC = sum(Hb)``: absolute and relative residuals.
    * Positivity of every indicator.
    * Ordering of the time constants ``tau_n < tau_inf < tau_b`` (a short
      solicitation relaxes faster than a permanent one, which relaxes faster than
      a fully saturated mass).
    """
    residual = (ds.hlc - ds.hb.sum(dim=1)).double()
    tau_b, tau_n, tau_inf = ds.cdt.unbind(dim=1)
    return pd.Series(
        {
            "max |HLC - sum(Hb)| (W/K)": residual.abs().max().item(),
            "max relative residual": (residual.abs() / ds.hlc.double()).max().item(),
            "share of positive indicators": (ds.indicators > 0).double().mean().item(),
            "share tau_n < tau_inf": (tau_n < tau_inf).double().mean().item(),
            "share tau_inf < tau_b": (tau_inf < tau_b).double().mean().item(),
        }
    )


def signal_features(ds: ThermalDataset, dt_hours: float = TIME_STEP_MINUTES / 60) -> pd.DataFrame:
    """Hand-crafted descriptors of each ``(T_int, U)`` pair.

    Features:
        * ``duty_cycle``: share of time steps with heating on.
        * ``mean_power_w``: average injected power.
        * ``energy_kwh``: total injected energy.
        * ``n_switches``: number of on/off transitions of ``U``.
        * ``delta_t``: final minus initial indoor temperature.
        * ``t_mean``, ``t_std``: level and variability of ``T_int``.
    """
    u = ds.excitation.double()
    t = ds.temperature.double()
    on = u > 0
    return pd.DataFrame(
        {
            "duty_cycle": on.double().mean(dim=1).numpy(),
            "mean_power_w": u.mean(dim=1).numpy(),
            "energy_kwh": (u.sum(dim=1) * dt_hours / 1000).numpy(),
            "n_switches": (on[:, 1:] != on[:, :-1]).sum(dim=1).numpy(),
            "delta_t": (t[:, -1] - t[:, 0]).numpy(),
            "t_mean": t.mean(dim=1).numpy(),
            "t_std": t.std(dim=1).numpy(),
        }
    )


def fit_first_order_rc(
    ds: ThermalDataset,
    dt_hours: float = TIME_STEP_MINUTES / 60,
    skip_steps: int = 1,
) -> pd.DataFrame:
    """Fit a one-resistance one-capacitance model to every simulation.

    The energy balance of a single thermal node reads
    ``U(t) = H * T(t) + C * dT/dt`` with ``T`` the indoor temperature measured
    from the boundary temperature. It is solved by least squares per simulation,
    which gives an "apparent" heat loss coefficient ``H`` (W/K), a capacitance
    ``C`` (Wh/K) and a time constant ``C / H`` (hours). These are deliberately
    crude: comparing them with the true indicators shows how much of the
    physics is directly visible in 8 hours of data.

    Args:
        ds: Simulations to fit.
        dt_hours: Sampling step in hours.
        skip_steps: Initial steps dropped (the first sample is the initial state).
    """
    t = ds.temperature.double()[:, skip_steps:]
    u = ds.excitation.double()[:, skip_steps:]
    dtdt = (t[:, 2:] - t[:, :-2]) / (2 * dt_hours)  # centred difference, K/h
    design = torch.stack([t[:, 1:-1], dtdt], dim=-1)  # (N, T-2, 2)
    target = u[:, 1:-1].unsqueeze(-1)  # (N, T-2, 1)
    coef = torch.linalg.lstsq(design, target).solution.squeeze(-1)  # (N, 2)
    h, c = coef[:, 0], coef[:, 1]
    return pd.DataFrame(
        {"rc_hlc": h.numpy(), "rc_capacity_wh_per_k": c.numpy(), "rc_tau_h": (c / h).numpy()}
    )


def normalized_step_response(
    ds: ThermalDataset,
    at_hours: Sequence[float] = (0.5, 1, 2, 4, 8),
    dt_minutes: float = TIME_STEP_MINUTES,
) -> pd.DataFrame:
    """Temperature rise per kW for simulations heated continuously (a pure step).

    For a linear building, ``(T(t) - T(t_1)) / P`` only depends on the building,
    not on the power level, so it isolates the information carried by the step
    response. Simulations whose heating ever switches off are returned as NaN.

    Args:
        ds: Simulations.
        at_hours: Times at which the normalised rise is read.
        dt_minutes: Sampling step.

    Returns:
        One column ``rise_per_kw_<t>h`` (K/kW) per requested time.
    """
    always_on = (ds.excitation > 0).all(dim=1)
    power_kw = ds.excitation[:, -1].double() / 1000
    t = ds.temperature.double()
    out = {}
    for h in at_hours:
        k = min(int(round(h * 60 / dt_minutes)), ds.n_timesteps - 1)
        rise = (t[:, k] - t[:, 1]) / power_kw
        out[f"rise_per_kw_{h:g}h"] = torch.where(always_on, rise, torch.nan).numpy()
    return pd.DataFrame(out)


def spearman_matrix(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation between every column of ``left`` and of ``right``."""
    ranks_left = left.rank()
    ranks_right = right.rank()
    out = pd.DataFrame(index=left.columns, columns=right.columns, dtype=float)
    for col in right.columns:
        out[col] = ranks_left.corrwith(ranks_right[col])
    return out


# -------------------------------------------------------------------------- figures


def plot_examples(
    ds: ThermalDataset,
    indices: Sequence[int],
    dt_minutes: float = TIME_STEP_MINUTES,
) -> Figure:
    """Plot ``T_int(t)`` and ``U(t)`` for a few simulations, one column each."""
    hours = np.arange(ds.n_timesteps) * dt_minutes / 60
    fig, axes = plt.subplots(
        2, len(indices), figsize=(3.2 * len(indices), 4.5), sharex=True, squeeze=False
    )
    for col, i in enumerate(indices):
        hlc = ds.hlc[i].item()
        tau_b = ds.cdt[i, 0].item()
        axes[0, col].plot(hours, ds.temperature[i].numpy(), color="tab:red", lw=1.2)
        axes[0, col].set_title(f"#{i}  HLC={hlc:.0f} W/K  τb={tau_b:.0f} h", fontsize=9)
        axes[1, col].step(hours, ds.excitation[i].numpy() / 1000, where="post", color="tab:blue")
        axes[1, col].set_xlabel("temps (h)")
    axes[0, 0].set_ylabel("T_int (°C)")
    axes[1, 0].set_ylabel("U (kW)")
    fig.tight_layout()
    return fig


def plot_distributions(df: pd.DataFrame, bins: int = 60, ncols: int = 3) -> Figure:
    """Histogram of every column of ``df``."""
    nrows = int(np.ceil(df.shape[1] / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows), squeeze=False)
    for ax, col in zip(axes.flat, df.columns, strict=False):
        ax.hist(df[col].to_numpy(), bins=bins, color="tab:gray", alpha=0.85)
        ax.set_title(col, fontsize=10)
    for ax in axes.flat[df.shape[1] :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame, title: str = "") -> Figure:
    """Annotated heatmap of a correlation matrix with a diverging scale in [-1, 1]."""
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * corr.shape[1], 0.8 + 0.5 * corr.shape[0]))
    im = ax.imshow(corr.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(corr.shape[0]), corr.index)
    for (r, c), v in np.ndenumerate(corr.to_numpy(dtype=float)):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_pairs(df: pd.DataFrame, max_points: int = 5000, seed: int = 0) -> Figure:
    """Scatter matrix (lower triangle) with histograms on the diagonal."""
    sub = df.sample(n=min(max_points, len(df)), random_state=seed)
    k = sub.shape[1]
    fig, axes = plt.subplots(k, k, figsize=(1.9 * k, 1.9 * k))
    for r in range(k):
        for c in range(k):
            ax = axes[r, c]
            if r == c:
                ax.hist(sub.iloc[:, c], bins=40, color="tab:gray")
            elif r > c:
                ax.scatter(sub.iloc[:, c], sub.iloc[:, r], s=1, alpha=0.3)
            else:
                ax.set_visible(False)
            if r == k - 1:
                ax.set_xlabel(sub.columns[c], fontsize=8)
            if c == 0 and r > 0:
                ax.set_ylabel(sub.columns[r], fontsize=8)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def plot_true_vs_estimate(
    true: np.ndarray, estimate: np.ndarray, label: str, max_points: int = 5000
) -> Figure:
    """Scatter of a crude estimate against the true indicator, with the identity line."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(true), size=min(max_points, len(true)), replace=False)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(true[idx], estimate[idx], s=2, alpha=0.3)
    lo, hi = np.percentile(np.concatenate([true, estimate]), [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"{label} vrai")
    ax.set_ylabel(f"{label} estimé")
    fig.tight_layout()
    return fig


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
    max_points: int = 5000,
    seed: int = 0,
) -> Figure:
    """Grid of predicted vs true scatter plots, one panel per indicator."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y_true), size=min(max_points, len(y_true)), replace=False)
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.8 * nrows), squeeze=False)
    for k, (ax, label) in enumerate(zip(axes.flat, labels, strict=False)):
        t, p = y_true[idx, k], y_pred[idx, k]
        lo, hi = np.percentile(np.concatenate([t, p]), [0.5, 99.5])
        ax.scatter(t, p, s=2, alpha=0.25)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(label)
        ax.set_xlabel("vrai")
        ax.set_ylabel("prédit")
    for ax in axes.flat[len(labels) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_history(history: pd.DataFrame) -> Figure:
    """Training and validation loss per epoch."""
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(history.index, history["train_loss"], "o-", label="entraînement")
    ax.plot(history.index, history["val_loss"], "o-", label="validation")
    ax.set_xlabel("époque")
    ax.set_ylabel("perte (NLL gaussienne, log)")
    ax.legend()
    fig.tight_layout()
    return fig
