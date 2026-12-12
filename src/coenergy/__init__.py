"""coEnergy assessment: predict building thermal indicators from indoor dynamics.

The package is organised in small modules imported by the report notebook:

* :mod:`coenergy.config` - constants, labels and data location.
* :mod:`coenergy.data` - loading the ``quentin_house`` simulations into a typed container.
* :mod:`coenergy.eda` - exploratory statistics and figures.
* :mod:`coenergy.models` - PyTorch models with per-family physical heads.
* :mod:`coenergy.training` - split, loss, GPU training loop and checkpoints.
* :mod:`coenergy.experiments` - training recipes shared by the notebook and the CLI.
* :mod:`coenergy.metrics` - metrics per indicator and per family.
* :mod:`coenergy.identifiability` - errors against the solicitation protocol.
"""

from coenergy.config import CDT_LABELS, default_data_dir, default_data_source
from coenergy.data import ThermalDataset, list_batch_files, list_batches, load_dataset

__all__ = [
    "CDT_LABELS",
    "ThermalDataset",
    "default_data_dir",
    "default_data_source",
    "list_batch_files",
    "list_batches",
    "load_dataset",
]

__version__ = "0.1.0"
