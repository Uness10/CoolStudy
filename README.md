# Learning building thermal indicators from short heating tests

coEnergy internship assessment (PFE 2027). The goal is to estimate a building's
thermal performance from **8 hours of indoor temperature and heating power**,
then to study which heating protocols make each indicator identifiable.

The deliverable is the executable report [`notebooks/assessment.ipynb`](notebooks/assessment.ipynb)
(written in French). All the logic lives in a typed, tested Python package
(`src/coenergy/`) that the notebook imports.

## The problem in one paragraph

Each of the 1,000,000 simulations used here (half of the `quentin_house` dataset) is
a variant of the same heavy, externally insulated two-zone house, heated for 8 h by a
pseudo-random on/off signal (PRBS). From the two time series $T_{int}(t)$ and $U(t)$ the
model predicts six indicators:

| Family | Indicators | Unit | Physical meaning |
|---|---|---|---|
| HLC | $HLC$ | W/K | Overall heat loss coefficient (heat lost per degree of temperature difference) |
| Hb | $HLC_{ext}$, $HLC_{mit}$ | W/K | Split of the HLC between the outside and the adjacent rooms, with $HLC = HLC_{ext} + HLC_{mit}$ |
| CDT | $\tau_b$, $\tau_n$, $\tau_\infty$ | h | Time constants describing the thermal inertia, with $\tau_n < \tau_\infty < \tau_b$ |

The core difficulty is physical: the time constants (20 to 370 h) are 2 to 50 times
longer than the test, so the building never gets close to steady state, and the HLC
has to be inferred from the shape of the transient response alone.

## Approach

1. **Exploratory analysis.** Checks the physical constraints in the data and shows that
   only 3 protocol parameters vary (heating power, minimum step length, probability of
   heating on). Simple summaries and a 1R1C fit fail, so the information lies in the
   dynamics.
2. **Physics-constrained multi-output model.** A temporal convolutional network (TCN)
   reads five input channels ($T$, $U$, $dT/dt$, elapsed time, cumulative energy). One
   output head per family enforces the constraints *by construction*: the HLC is the
   sum of its predicted components, and the time constants are built as positive
   increments. Each head also predicts a log-variance (Gaussian likelihood loss), so the
   model reports its own calibrated uncertainty.
3. **Identifiability study.** The protocol is drawn independently of the building, so
   the test set behaves like a controlled experiment. The study measures how errors
   depend on each protocol parameter, the HLC vs inertia trade-off, the effect of test
   duration, and the robustness to sensor noise.
4. **Alignment with coEnergy's research.** The study reuses the tools of Nassif et al.
   (SSRN 6928008): the 95th-percentile error metric, a k-nearest-neighbour surrogate of
   the RMSE to choose the excitation, noise-augmented training, and their CNN-GRU
   architecture as a comparison.

## Key results

| Result | Evidence |
|---|---|
| The TCN beats both baselines on every family: R² of 0.41 to 0.48 per family, median error of about 10 % on the HLC | §4 |
| A CNN-GRU with 4× fewer parameters reaches exactly the same score: the ceiling comes from the information in 8 h of data, not from the architecture | §4.1 |
| $HLC_{ext}$ is well identified (R² 0.72), the HLC and time constants moderately (0.43 to 0.48), and $HLC_{mit}$ is not identifiable (0.09) without measuring the adjacent room | §4, §5.9 |
| Test duration is the main lever: HLC R² rises from 0.09 at 2 h to 0.43 at 8 h and is not saturated yet | §5.5 |
| Heating power (4 to 8 kW) has no effect, and protocol shape mostly matters for avoiding one bad region (short steps with a low heating rate) | §5.1, §5.2 |
| The surrogate optimum is a *region* rather than a point (steps ≥ ~0.75 h, heating on 60 to 80 % of the time), checked across 8 random splits | §5.6 |
| 0.1 °C of sensor noise makes a model trained on clean data collapse (R² < 0); noise-aware training recovers part of the accuracy and keeps the uncertainty calibrated | §5.8 |

Operational recommendations and limitations are in §6.

## Repository layout

```
notebooks/assessment.ipynb   executable report (French)
src/coenergy/
  config.py                  constants, labels, data location
  data.py                    typed loading of the simulations (reads the zips directly)
  eda.py                     exploratory statistics and figures
  models.py                  TCN, CNN-GRU and MLP with physics-constrained heads
  training.py                split, loss, sensor noise, GPU training loop, checkpoints
  experiments.py             named training recipes shared by the notebook and the CLI
  metrics.py                 metrics per indicator and per family (incl. RMSE and p95)
  identifiability.py         protocol sensitivity, k-NN surrogate, calibration, figures
  cli.py                     `coenergy-train` command
tests/                       unit tests on synthetic data (no dataset needed)
models/                      trained weights and saved test predictions
util_assessement.py          loader provided with the assessment (unchanged)
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
uv sync              # create .venv from uv.lock
uv run pytest        # 32 unit tests, CPU only, a few seconds
uv run jupyter lab   # open notebooks/assessment.ipynb
```

**The notebook does not need a GPU to be re-run.** The trained weights are stored
in `models/<recipe>/model.pt` and are reloaded instead of retrained, so a full
"Restart & Run All" works on CPU; most of the time goes into predicting the test set.

The identifiability analysis can even be redone without the dataset:
`models/identifiabilite/tcn_test.csv.gz` (and `tcn_noise_test.csv.gz`) hold the test
predictions, predicted uncertainties and protocol descriptors.

## Data

Leave the Google Drive archives (`RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min-*.zip`) in
the project root. The loader reads the batches straight from the zips, with no
extraction, and counts batches shared by several archives only once.

Alternatives: unpack the batches to
`data/quentin_house/RT2012ITElourd_2Z_m03d02_h08_dur8h_dt2min/batch_*.pt`, or point the
`COENERGY_DATA_DIR` environment variable to another folder. An unpacked folder takes
priority over the zips.

## Training the models (GPU)

All models are trained with the same command, either from a terminal (recommended
for long runs) or from the notebook (`RETRAIN = True`).

| Recipe | Model | Used in | Time on a recent GPU |
|---|---|---|---|
| `mlp` | dense baseline | §4 | a few minutes |
| `tcn` | main model | §4, §5 | about 1 h |
| `tcn --hours 2/4/6` | TCN on truncated tests | §5.5 | under 1 h each |
| `cnn-gru` | architecture of the coEnergy paper | §4.1 | about 1 h |
| `tcn-noise` | TCN trained with sensor noise (0.1 °C on $T$, 1 % on $U$) | §5.8 | about 1 h |

```powershell
uv run --no-sync coenergy-train tcn
uv run --no-sync coenergy-train tcn --hours 4
uv run --no-sync coenergy-train tcn-noise
```

Each run writes `models/<recipe>/model.pt` (best validation epoch) and
`test_metrics.csv`. Engineering choices worth knowing:

* **Resumable training.** The full state is saved after every epoch in
  `last_state.pt`. If a run stops (closed window, reboot, `Ctrl+C`), the same command
  resumes after the last finished epoch. Add `--retrain` to start from scratch.
* **Fast data path.** The training set (about 2 GB) is copied once to GPU memory when
  enough is free, otherwise it is streamed from RAM. Mixed precision is on by default,
  while the physical heads and the loss stay in float32.
* **Useful options:** `--epochs`, `--batch-size` (lower it if the GPU runs out of
  memory), `--lr`, `--max-minutes`, `--max-batches` (quick test on less data),
  `--device cpu`, `--no-amp`.
* **Quick CPU check of the whole pipeline:**
  `uv run coenergy-train tcn-small --max-batches 1 --device cpu`.

### CUDA on Windows

`uv.lock` pins the standard PyPI wheel of PyTorch, which is CPU-only on Windows. Swap
in the CUDA build once, then run every command with `--no-sync` so that uv does not
reinstall the CPU wheel:

```powershell
uv pip install torch --index-url https://download.pytorch.org/whl/cu132 --reinstall-package torch
uv run --no-sync python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and the GPU name; if not, update the NVIDIA driver.
PyTorch 2.15 targets CUDA 13 and no longer supports GTX 10xx (Pascal) cards. On those,
install `"torch==2.14.*"` from the `cu126` index instead.

## Reference

R. Nassif, S. Guernouti, P. Stabat, M. Cohen, *Building-specific excitation
optimization and simulation-driven machine learning for rapid in situ identification
of the heat loss coefficient*, preprint, SSRN 6928008, 2026. The assessment dataset
corresponds to phase 1 (off-site design of experiments) of this method. §6.4 of the
notebook discusses how this work would extend to the full pipeline.
