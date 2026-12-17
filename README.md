# coEnergy assessment

Predicting building thermal indicators (HLC, Hb, time constants) from indoor
temperature and heating power time series simulated for the `quentin_house` building.

## Setup

```bash
uv sync                      # creates .venv from uv.lock (runtime + dev tools)
uv run jupyter lab           # open notebooks/assessment.ipynb
uv run pytest                # unit tests (synthetic data, no dataset needed)
```

## Data

The simple option is to leave the Google Drive zips
(`RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min-*.zip`) in the project root. The loader
reads the batches straight from the archives, so nothing needs to be unpacked, and
batches that appear in several zips are counted once.

You can also unpack the batches to
`data/quentin_house/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min/batch_*.pt`, or point the
`COENERGY_DATA_DIR` environment variable at another folder. An unpacked folder takes
priority over the zips.

## Layout

```
src/coenergy/        Python package imported by the notebook
  config.py          constants, labels, data location
  data.py            typed loading of the simulations
  eda.py             exploratory statistics and figures
  models.py          PyTorch models (TCN, CNN-GRU, MLP) with per-family physical heads
  training.py        split, loss, sensor noise, GPU training loop, checkpoints and resume
  experiments.py     named training recipes shared by the notebook and the CLI
  metrics.py         metrics per indicator and per family
  identifiability.py errors, uncertainty and optimal protocol (k-NN surrogate)
  cli.py             `coenergy-train` command
util_assessement.py  loader provided with the assessment (unchanged)
notebooks/           executable report
models/              trained models, one folder per recipe (created by training)
tests/               unit tests
```

## Training on a GPU (Windows, NVIDIA)

The `uv.lock` pins the standard PyPI wheel of PyTorch, which is CPU-only on Windows.
Swap in the CUDA build once, then run every command with `--no-sync` so that uv does
not put the CPU wheel back.

```powershell
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cu132 --reinstall-package torch
uv run --no-sync python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and the name of your GPU. If it prints `False`, update
the NVIDIA driver. PyTorch 2.15 is built for CUDA 13 and no longer supports
GTX 10xx (Pascal) or older cards: on such a card install the previous release instead
with `uv pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu126 --reinstall-package torch`.

Then either train from the notebook:

```powershell
uv run --no-sync jupyter lab        # run notebooks/assessment.ipynb top to bottom
```

or from a terminal, which is safer for a long run (the notebook then just reloads the
result):

```powershell
uv run --no-sync coenergy-train mlp   # baseline, a few minutes
uv run --no-sync coenergy-train tcn   # main model, about 1 h on a recent GPU
```

What to expect:

* Each model is written to `models/<recipe>/model.pt` (weights of the best validation
  epoch), with `test_metrics.csv` when trained from the terminal.
* The full training state is saved after every epoch in `models/<recipe>/last_state.pt`.
  If the run stops (closed window, reboot, `Ctrl+C`), run the same command or cell
  again: it resumes after the last finished epoch.
* Re-running the notebook reloads `model.pt` instead of training again. Set
  `RETRAIN = True` in the notebook, or pass `--retrain`, to start from scratch.
* The training data (about 2 GB) is copied to GPU memory when at least twice that is
  free, otherwise it is streamed from RAM. Mixed precision is on by default.
* If the GPU runs out of memory, lower the batch size: `--batch-size 512` (or
  `run_experiment("tcn", ..., batch_size=512)` in the notebook). Useful options:
  `--epochs`, `--lr`, `--max-minutes`, `--max-batches` (quick test on fewer data),
  `--device cpu`, `--no-amp`.
* Train and evaluate on the same data: the notebook loads all available batches
  (`MAX_BATCHES = None`), and so does the command by default, so both use the same
  80 / 10 / 10 split.

Quick check on CPU, without the GPU: `uv run pytest` trains tiny models on synthetic
data, and `uv run coenergy-train tcn-small --max-batches 1 --device cpu` runs the
whole pipeline on one batch.

## Identifiability study (notebook section 5)

Section 5 reuses the trained `tcn` model: it only predicts the test set, so it runs in a
few minutes. It also writes `models/identifiabilite/tcn_test.csv.gz` (test predictions,
predicted uncertainties and protocol descriptors), which is enough to redo the analysis
without the dataset or a GPU.

The test-duration study (section 5.5) needs three more models, trained on the first
2, 4 and 6 hours of each series. Train them from a terminal on the GPU, then re-run the
notebook:

```powershell
uv run --no-sync coenergy-train tcn --hours 2
uv run --no-sync coenergy-train tcn --hours 4
uv run --no-sync coenergy-train tcn --hours 6
```

They land in `models/tcn-2h/`, `models/tcn-4h/` and `models/tcn-6h/`, and resume after an
interruption like any other run. Add `--epochs 15` for a quicker, slightly less accurate
run. Section 5.5 uses whichever of these models exist.

## Follow-up of the coEnergy preprint (Nassif et al., SSRN 6928008)

The dataset reproduces phase 1 of the method in that paper, so the notebook now uses
the paper's tools where they apply:

* **Metrics**: every per-indicator table also reports `|e| p95`, the 95th percentile of
  the absolute error (the paper's reliability metric). Section 5.7 checks that it grows
  linearly with the RMSE across protocols (paper, Fig. 13).
* **Optimal protocol** (section 5.6): a k-nearest-neighbour surrogate of the RMSE over
  the protocol parameters (`identifiability.ProtocolSurrogate`), minimised per family
  on one half of the test set and scored on the other (`identifiability.optimal_protocols`).
  `identifiability.optimum_stability` repeats this over several splits to show how
  firmly the optimum is pinned down. Runs from `tcn_test.csv.gz`, no GPU needed.
* **Sensor noise** (section 5.8): `training.SensorNoise` adds Gaussian noise to `T_int`
  (0.1 degC) and `U` (1 %) at every training step. `predict(..., noise=...)` evaluates any
  model on noisy measurements with a fixed seed.
* **CNN-GRU** (section 4.1): `models.CNNGRURegressor`, the paper's architecture, with the
  same inputs and physical heads as the TCN.

Two extra models feed sections 4.1 and 5.8. Train them on the GPU, then re-run the
notebook (or set `TRAIN_EXTRA = True` in section 4.1 to train them from the notebook):

```powershell
uv run --no-sync coenergy-train cnn-gru     # about 1 h or more (the GRU is sequential)
uv run --no-sync coenergy-train tcn-noise   # about 1 h, tested on noisy inputs
```

They land in `models/cnn-gru/` and `models/tcn-noise/`. Without them, those two
sections print the command to run and the rest of the notebook is unaffected.
Section 5.8 also writes `models/identifiabilite/tcn_noise_test.csv.gz`.
