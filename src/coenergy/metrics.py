"""Evaluation metrics, per indicator and per indicator family."""

from __future__ import annotations

import pandas as pd
import torch

from coenergy.models import FAMILIES


def per_indicator_metrics(
    y_true: torch.Tensor, y_pred: torch.Tensor, labels: tuple[str, ...]
) -> pd.DataFrame:
    """MAE, RMSE, 95th percentile of the absolute error, MAPE, median APE, R2 and bias.

    RMSE and the 95th percentile of the absolute error (``|e| p95``, in physical
    units) are the two metrics of Nassif et al. (coEnergy preprint, SSRN 6928008):
    RMSE drives the choice of the excitation (section 2.1.2) and ``|e| p95`` is the
    tolerance guaranteed for 95 % of the simulated scenarios (section 2.2.2).

    Args:
        y_true: ``(N, K)`` true indicators.
        y_pred: ``(N, K)`` predictions, same units.
        labels: Names of the ``K`` columns.
    """
    t, p = y_true.double(), y_pred.double()
    err = p - t
    ape = err.abs() / t.abs()
    ss_res = (err**2).sum(dim=0)
    ss_tot = ((t - t.mean(dim=0)) ** 2).sum(dim=0)
    return pd.DataFrame(
        {
            "MAE": err.abs().mean(dim=0).numpy(),
            "RMSE": err.pow(2).mean(dim=0).sqrt().numpy(),
            "|e| p95": err.abs().quantile(0.95, dim=0).numpy(),
            "MAPE (%)": 100 * ape.mean(dim=0).numpy(),
            "APE médiane (%)": 100 * ape.median(dim=0).values.numpy(),
            "APE p90 (%)": 100 * ape.quantile(0.9, dim=0).numpy(),
            "R2": (1 - ss_res / ss_tot).numpy(),
            "biais": err.mean(dim=0).numpy(),
        },
        index=list(labels),
    )


def per_family_metrics(per_indicator: pd.DataFrame) -> pd.DataFrame:
    """Average the per-indicator scale-free metrics within each family (HLC, Hb, CDT)."""
    cols = ["MAPE (%)", "APE médiane (%)", "R2"]
    rows = {family: per_indicator.iloc[list(idx)][cols].mean() for family, idx in FAMILIES.items()}
    return pd.DataFrame(rows).T


def absolute_percentage_errors(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """Per-simulation absolute percentage error, ``(N, K)``, in %."""
    return 100 * (y_pred.double() - y_true.double()).abs() / y_true.double().abs()


def constraint_violations(y_pred: torch.Tensor) -> pd.Series:
    """Check that predictions satisfy ``HLC = sum(Hb)`` and ``tau_n < tau_inf < tau_b``."""
    p = y_pred.double()
    return pd.Series(
        {
            "max |HLC - sum(Hb)| / HLC": ((p[:, 0] - p[:, 1:3].sum(dim=1)).abs() / p[:, 0])
            .max()
            .item(),
            "share tau_n < tau_inf < tau_b": ((p[:, 4] < p[:, 5]) & (p[:, 5] < p[:, 3]))
            .double()
            .mean()
            .item(),
            "share positive": (p > 0).double().mean().item(),
        }
    )
