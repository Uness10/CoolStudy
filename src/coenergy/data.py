"""Loading of the ``quentin_house`` simulations into a typed container.

The raw files are pickled ``ToSaveSimul`` objects (one per batch of 50 000
simulations). The provided helper :mod:`util_assessement` registers the classes
pickle needs; this module wraps it to expose inputs, targets and solicitation
parameters with explicit names and shapes.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coenergy.config import CDT_LABELS, TIME_STEP_MINUTES
from util_assessement import ToSaveSimul, combine_batches, load_single_batch

#: A place batches can be read from: a folder of ``batch_*.pt`` files, a zip
#: archive downloaded from Google Drive, or several of those.
DataSource = str | Path | Sequence[str | Path]

_BATCH_RE = re.compile(r"(?:^|/)(batch_\d+\.pt)$")


@dataclass(frozen=True)
class ThermalDataset:
    """Simulations of one building, aligned on the first (simulation) axis.

    Attributes:
        temperature: Indoor air temperature ``T_int(t)``, shape ``(N, T)``, in degC.
        excitation: Heating/cooling solicitation ``U(t)``, shape ``(N, T)``, in W.
        indicators: Target vector ``[HLC, Hb..., tau_b, tau_n, tau_inf]``, shape ``(N, K)``.
        indicator_labels: Names of the ``K`` indicator columns.
        hb_labels: Names of the ``Hb`` components (e.g. external, adjacent spaces).
        solicitation: Parameters of the solicitation protocol, shape ``(N, P)``.
        solicitation_names: Names of the ``P`` solicitation parameters.
    """

    temperature: torch.Tensor
    excitation: torch.Tensor
    indicators: torch.Tensor
    indicator_labels: tuple[str, ...]
    hb_labels: tuple[str, ...]
    solicitation: torch.Tensor
    solicitation_names: tuple[str, ...]

    def __post_init__(self) -> None:
        n = self.temperature.shape[0]
        for name in ("excitation", "indicators", "solicitation"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(f"{name} has {getattr(self, name).shape[0]} rows, expected {n}")
        if self.indicators.shape[1] != len(self.indicator_labels):
            raise ValueError("indicator_labels does not match the indicators width")

    def __len__(self) -> int:
        return int(self.temperature.shape[0])

    @property
    def n_timesteps(self) -> int:
        """Length ``T`` of each time series."""
        return int(self.temperature.shape[-1])

    @property
    def hlc(self) -> torch.Tensor:
        """Global heat loss coefficient, shape ``(N,)``, W/K."""
        return self.indicators[:, 0]

    @property
    def hb(self) -> torch.Tensor:
        """Boundary decomposition of the HLC, shape ``(N, len(hb_labels))``, W/K."""
        return self.indicators[:, 1 : 1 + len(self.hb_labels)]

    @property
    def cdt(self) -> torch.Tensor:
        """Time constants ``(tau_b, tau_n, tau_inf)``, shape ``(N, 3)``, hours."""
        return self.indicators[:, 1 + len(self.hb_labels) :]

    def subset(self, index: torch.Tensor | np.ndarray | Sequence[int] | slice) -> ThermalDataset:
        """Return the simulations selected by ``index`` (a view when possible)."""
        if not isinstance(index, slice):
            index = torch.as_tensor(np.asarray(index), dtype=torch.long)
        return ThermalDataset(
            temperature=self.temperature[index],
            excitation=self.excitation[index],
            indicators=self.indicators[index],
            indicator_labels=self.indicator_labels,
            hb_labels=self.hb_labels,
            solicitation=self.solicitation[index],
            solicitation_names=self.solicitation_names,
        )

    def truncate(self, hours: float, dt_hours: float = TIME_STEP_MINUTES / 60) -> ThermalDataset:
        """Keep only the first ``hours`` of every series (a shorter measurement).

        Indicators and solicitation parameters are unchanged; the series are views,
        so no memory is copied.
        """
        n_steps = int(round(hours / dt_hours))
        if not 0 < n_steps <= self.n_timesteps:
            raise ValueError(f"hours must be in (0, {self.n_timesteps * dt_hours:g}]")
        return replace(
            self,
            temperature=self.temperature[:, :n_steps],
            excitation=self.excitation[:, :n_steps],
        )

    def sample(self, n: int, seed: int = 0) -> ThermalDataset:
        """Return ``n`` simulations drawn without replacement (reproducible)."""
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(self), generator=g)[: min(n, len(self))]
        return self.subset(idx)

    def to_frame(self) -> pd.DataFrame:
        """Tabular view: one row per simulation, indicators then solicitation parameters."""
        data = torch.cat([self.indicators, self.solicitation], dim=1).double().numpy()
        return pd.DataFrame(data, columns=[*self.indicator_labels, *self.solicitation_names])


def list_batch_files(folder: str | Path) -> list[Path]:
    """List the ``batch_*.pt`` files of a scenario folder, in numeric order.

    Raises:
        FileNotFoundError: If the folder does not exist or holds no batch file.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(folder.glob("batch_*.pt"), key=_batch_number)
    if not files:
        raise FileNotFoundError(f"No batch_*.pt files found in {folder}")
    return files


@dataclass(frozen=True)
class BatchRef:
    """Location of one batch file, on disk or inside a zip archive."""

    name: str
    path: Path
    member: str | None = None

    def load(self) -> ToSaveSimul:
        """Read the batch into memory."""
        if self.member is None:
            return load_single_batch(self.path)
        with zipfile.ZipFile(self.path) as archive:
            buffer = io.BytesIO(archive.read(self.member))
        data = torch.load(buffer, weights_only=False)
        if not isinstance(data, ToSaveSimul):
            raise ValueError(f"Expected ToSaveSimul in {self.path}:{self.member}, got {type(data)}")
        return data


def _batch_number(path: str | Path) -> int:
    match = re.search(r"batch_(\d+)\.pt$", str(path))
    return int(match.group(1)) if match else -1


def list_batches(source: DataSource) -> list[BatchRef]:
    """List the batches available in ``source``, without loading them.

    Batches with the same file name found in several places (Google Drive splits
    a download into overlapping zips) are counted once.

    Args:
        source: A folder of ``batch_*.pt`` files, a ``.zip`` archive, or a sequence
            of folders and archives.

    Raises:
        FileNotFoundError: If no batch is found.
    """
    sources = [source] if isinstance(source, str | Path) else list(source)
    refs: dict[str, BatchRef] = {}
    for item in map(Path, sources):
        if item.suffix == ".zip":
            with zipfile.ZipFile(item) as archive:
                for member in archive.namelist():
                    match = _BATCH_RE.search(member)
                    if match:
                        refs.setdefault(match.group(1), BatchRef(match.group(1), item, member))
        else:
            for path in list_batch_files(item):
                refs.setdefault(path.name, BatchRef(path.name, path))
    if not refs:
        raise FileNotFoundError(f"No batch_*.pt files found in {source}")
    return sorted(refs.values(), key=lambda ref: _batch_number(ref.name))


def from_simulations(sim: ToSaveSimul, round_decimals: int | None = 1) -> ThermalDataset:
    """Build a :class:`ThermalDataset` from a raw ``ToSaveSimul`` object.

    Args:
        sim: Raw simulations, as returned by :func:`util_assessement.load_simulation_data`.
        round_decimals: Rounding applied to ``T_int`` and ``U`` to mimic sensor
            resolution, as in the assessment example. ``None`` keeps raw values.
    """
    temperature = sim.indoor_temperature
    excitation = sim.indoor_U
    if round_decimals is not None:
        temperature = temperature.round(decimals=round_decimals)
        excitation = excitation.round(decimals=round_decimals)
    hb_labels = tuple(str(label) for label in sim.Hb_labels)
    indicators = torch.cat([sim.HLC.reshape(-1, 1), sim.Hb, sim.CDT], dim=1)
    return ThermalDataset(
        temperature=temperature,
        excitation=excitation,
        indicators=indicators,
        indicator_labels=("HLC", *hb_labels, *CDT_LABELS),
        hb_labels=hb_labels,
        solicitation=sim.solicitation,
        solicitation_names=tuple(str(name) for name in sim.solicitation_field_names),
    )


def load_dataset(
    source: DataSource,
    max_batches: int | None = None,
    round_decimals: int | None = 1,
) -> ThermalDataset:
    """Load (part of) the simulations into memory.

    Args:
        source: See :func:`list_batches`. Zip archives are read directly, so the
            data never needs to be unpacked on disk.
        max_batches: Load only the first ``max_batches`` batches (50 000
            simulations each). ``None`` loads everything (about 100 MB of RAM per batch).
        round_decimals: See :func:`from_simulations`.
    """
    refs = list_batches(source)
    if max_batches is not None:
        refs = refs[:max_batches]
    sim = combine_batches([ref.load() for ref in refs])
    return from_simulations(sim, round_decimals=round_decimals)
