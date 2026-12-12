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
util_assessement.py  loader provided with the assessment (unchanged)
notebooks/           executable report
tests/               unit tests
```
