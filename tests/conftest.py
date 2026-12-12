"""Synthetic batches that mimic the structure of the quentin_house files."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from util_assessement import ToSaveSimul

SOLICITATION_NAMES = [
    "max_power_wat",
    "start_amplitude_wat",
    "end_amplitude_wat",
    "start_period_hours",
    "end_period_hours",
    "transition_speed",
    "phase_shift",
    "average_fluctuation_wat",
    "prbs_min_duration_hours",
    "prbs_max_duration_hours",
    "prbs_probability_on",
    "prbs_seed",
]


def make_batch(n: int, n_steps: int = 240, seed: int = 0) -> ToSaveSimul:
    """Simulate ``n`` one-node RC buildings driven by a random on/off signal."""
    g = torch.Generator().manual_seed(seed)
    hb = 50 + 100 * torch.rand(n, 2, generator=g)
    hlc = hb.sum(dim=1)
    tau = 50 + 100 * torch.rand(n, generator=g)
    cdt = torch.stack([tau, 0.3 * tau, 0.9 * tau], dim=1)
    power = 4000 + 4000 * torch.rand(n, generator=g)
    on = (torch.rand(n, n_steps, generator=g) < 0.7).float()
    u = on * power[:, None]
    dt = 2 / 60
    temp = torch.empty(n, n_steps)
    temp[:, 0] = 4.3
    for k in range(1, n_steps):
        temp[:, k] = temp[:, k - 1] + dt / tau * (u[:, k - 1] / hlc - temp[:, k - 1])
    solicitation = torch.zeros(n, len(SOLICITATION_NAMES))
    solicitation[:, 0] = power
    solicitation[:, 8] = torch.rand(n, generator=g)
    solicitation[:, 9] = 2 * solicitation[:, 8]
    solicitation[:, 10] = 0.7
    return ToSaveSimul(
        HLC=hlc,
        CDT=cdt,
        indoor_temperature=temp,
        indoor_U=u,
        solicitation=solicitation,
        solicitation_field_names=SOLICITATION_NAMES,
        Hb=hb,
        Hb_labels=["HLC_mit", "HLC_ext"],
    )


@pytest.fixture
def batch_folder(tmp_path: Path) -> Path:
    """Folder with three small batch files."""
    for i in range(3):
        torch.save(make_batch(20, seed=i), tmp_path / f"batch_{i}.pt")
    return tmp_path
