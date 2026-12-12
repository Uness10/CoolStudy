"""Project-wide constants and data location."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

#: Name of the simulated building scenario folder given in the assessment.
BUILDING_SIMULATION: Final[str] = "RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min"

#: Environment variable that overrides the dataset root folder.
DATA_ENV_VAR: Final[str] = "COENERGY_DATA_DIR"

#: Labels of the three time constants stored in ``ToSaveSimul.CDT`` (hours).
CDT_LABELS: Final[tuple[str, str, str]] = ("tau_b", "tau_n", "tau_inf")

#: Sampling step of the simulated time series, in minutes (``dt2min``).
TIME_STEP_MINUTES: Final[float] = 2.0

#: Project root (folder that holds ``pyproject.toml``).
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    """Return the folder expected to hold the ``batch_*.pt`` files.

    Resolution order:

    1. ``$COENERGY_DATA_DIR`` if set. It may point either to the scenario folder
       itself or to the ``quentin_house`` folder that contains it.
    2. ``<project root>/data/quentin_house/<BUILDING_SIMULATION>``.

    Returns:
        Path to the scenario folder. Existence is not checked here.
    """
    env = os.environ.get(DATA_ENV_VAR)
    root = Path(env).expanduser() if env else PROJECT_ROOT / "data" / "quentin_house"
    candidate = root / BUILDING_SIMULATION
    return candidate if candidate.is_dir() else root


def default_data_source() -> Path | list[Path]:
    """Where the notebook reads the simulations from by default.

    The data folder of :func:`default_data_dir` when it holds batch files,
    otherwise the ``<BUILDING_SIMULATION>*.zip`` archives found in the project root
    (as downloaded from Google Drive, left zipped).
    """
    folder = default_data_dir()
    if folder.is_dir() and any(folder.glob("batch_*.pt")):
        return folder
    archives = sorted(PROJECT_ROOT.glob(f"{BUILDING_SIMULATION}*.zip"))
    return archives or folder


#: Folder where trained models and their checkpoints are written.
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
