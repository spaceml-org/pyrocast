# Pyrocast

![Pyrocast logo](assets/pyrocast_logo_colour.png)

## Introduction

Pyrocast is an end-to-end machine learning pipeline for the prediction of extreme and dangerous wildfires. More specifically the code in this repository allows you to find, forecast and understand the causal drivers of pyrocumulonimbus (pyroCb) clouds, precursors of the largest and most unpredictable wildfires. The pipeline includes:

* `loaders` to download and format the data
* `nrl_algorithm` to find pyrocumulonimbus clouds and label the data
* `models` to forecast the pyrocumulonimbus clouds, as in Tazi et al. (2022)
* `icp` to understand the causal drivers of the pyrocumulonimbus clouds, as in Díaz Salas-Porras et al. (2022)

The pipeline is discussed in more details across two papers:

* Tazi, K., Díaz Salas-Porras, E., Braude, A., Okoh, D., Lamb, K. D., Watson-Parris, D., Harder, P., & Meinert, N. (2022). Pyrocast: a Machine Learning Pipeline to Forecast Pyrocumulonimbus (PyroCb) Clouds. *Tackling Climate Change with Machine Learning: workshop at NeurIPS 2022*. https://doi.org/10.48550/arXiv.2211.13052
* Díaz Salas-Porras, E., Tazi, K., Braude, A., Okoh, D., Lamb, K. D., Watson-Parris, D., Harder, P., & Meinert, N. (2022). Identifying the Causes of Pyrocumulonimbus (PyroCb). *NeurIPS 2022 Workshop on Causal Machine Learning for Real-World Impact*. https://doi.org/10.48550/arXiv.2211.08883

If you use this code, please cite Tazi et al. (2022) (see [`CITATION.cff`](CITATION.cff)). [Papers](#papers) describes how to reproduce their results.

## Data

Get in touch with jodie@fdl.ai to get access to the data on [Google Cloud Storage](https://console.cloud.google.com/storage/browser/eu-aerosols-spaceml).


The data is in a [Zarr format](https://zarr.readthedocs.io/en/stable/), this allows us to load data that is associated to each hour of each day of each wildfire event using the ID numbers found in the `wildfire_events.csv` file. The data for the geostationary imagery, the pyrocast flags and masks and fuel and weather data each have their own Zarr directory.

Extracting data from a zarr folder event will yield Nx200x200 cube where N corresponds to the different wavelength channels, climate fields, etc.. These are detailed in the tables below.

### Flags and masks

PyroCb_flags.zarr (array shape = 1)
| N | Content |
|---|---|
| 0 | PyroCb flag, whether or not scene contains PyroCb |

PyroCb_mask.zarr (array shape = 1 x 200 x 200)
| N | Content |
|---|---|
| 0 | PyroCb mask, classification of pixel types according to NRL PyroCb algorithm |

### Geostationary imagery

Array shape = 18 x 200 x 200

Only some dimensions have entries which depend on the satellite source.

Himawari-8 
| N | Channel wavelength [μm]|
|---|---|
| 0| 0.47| 
| 2| 0.64|
| 3| 0.86|
| 6|  3.9|
|13| 11.2| 
|15| 13.3| 

GOES-16 / GOES-17
| N | Channel wavelength [μm]|
|---|---|
| 0| 0.47| 
| 1| 0.64|
| 2| 0.86|
| 6|  3.9|
|13| 11.2| 
|15| 13.3| 

### Weather and fuel

Array shape = 19 x 200 x 200

| N | Content |
|---|---|
| 1| 10m v component of wind |
| 2| 10m wind gust since previous post processing|
| 3| boundary layer height|
| 4| convective available potential energy|
| 5| convective inhibition|
| 6| geopotential|
| 7| surface latent heat flux
| 8| surface sensible heat flux|
| 9| surface vertical velocity |
|10| component of wind at 250hPa |
|11| v component of wind at 250hPa |
|12| fraction of high vegetation |
|13| fraction of low vegetation |
|14| type of high vegetation|
|15| type of low vegetation |
|16| relative humidity at 650hPa|
|17| relative humidity at 750hPa|
|18| relative humidity at 850hPa|

### Elevation

The ICP altitude variable uses the 5-minute global relief grid ETOPO5 ([NOAA NCEI](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem:3141), [download](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO5/TOPO/ETOPO5/ETOPO5.DAT)), averaged over 3x3 blocks to 0.25°. The ICP configs expect the result at `${PYROCAST_DATA}/Elevation/elev.0.25-deg.nc` (`data.elevation_path`):

```python
import numpy as np, xarray as xr

z = np.fromfile("ETOPO5.DAT", dtype=">i2").reshape(2160, 4320).astype("f4")
da = xr.DataArray(
    z,
    coords={"lat": 90 - np.arange(2160) / 12, "lon": np.arange(4320) / 12},
    dims=("lat", "lon"),
)
xr.Dataset({"data": da.coarsen(lat=3, lon=3).mean()}).to_netcdf("elev.0.25-deg.nc")
```

Reference: U.S. Geological Survey & National Geophysical Data Center (1988). *5-minute Gridded Global Relief Data (ETOPO5)* [Dataset]. NOAA National Centers for Environmental Information. https://doi.org/10.7289/V5D798BF

## Forecast model training

Install the package (Python >= 3.10) and set `PYROCAST_DATA` to the directory holding `Geostationary_imagery`, `climate_and_fuel`, `PyroCb_flags_and_masks`, `wildfire_snapshots.csv` and `pyrocb_events.csv`. The configs set `data.root: ${PYROCAST_DATA}`, which is replaced by the value of `PYROCAST_DATA` when a config is loaded; loading fails if it is not set.

```bash
pip install -e ".[dev]"
export PYROCAST_DATA=/path/to/pyrocast/data
pyrocast-train-rf --config configs/random_forest.yaml
pyrocast-train-cnn --config configs/cnn.yaml
```

`configs/random_forest.yaml` and `configs/cnn.yaml` train on every event; the `*_smoke.yaml` versions use the first 100 events as a quick check. After training, [`examples/forecast.ipynb`](examples/forecast.ipynb) loads both models and evaluates them on their test sets.

Each config sets a `mode`:

| Mode | Inputs | Label |
|---|---|---|
| `detection` | imagery and/or ERA5 at hour t | PyroCb flag at t |
| `forecast` | imagery and/or ERA5 at hour t | PyroCb flag at t + 6h |
| `forecast_oracle` | imagery at t, ERA5 at t + 6h (a perfect weather forecast) | PyroCb flag at t + 6h |

`forecast_oracle` needs `inputs: era5` or `inputs: both`. `era5_variables` restricts the ERA5 inputs, e.g. `[cape, blh, r650]`. All modes share the hourly flag table cached at `data.index_cache`. The random forest uses 11 statistics of every channel (mean, std, min, max and the 1, 5, 25, 50, 75, 95 and 99th percentiles), cached per event hour at `data.feature_cache`.

`split.scheme` is `holdout` (one train/test split), `event_cv` (5 folds of randomly assigned wildfires) or `spatial_cv` (5 folds from k-means on wildfire latitude and longitude). All observations of a wildfire are always in the same fold.

A config can hold several runs in a `grid` section, mapping config keys (dotted for nested ones) to the values to sweep, with optional named values that set several keys at once and an `exclude` list of combinations to skip:

```yaml
grid:
  split.scheme: {event: event_cv, spatial: spatial_cv}
  mode: [detection, forecast]
  inputs:
    gs: {inputs: geostationary}
    w3: {inputs: era5, era5_variables: [cape, blh, r650]}
exclude:
  - {mode: detection, inputs: w3}
```

Every combination runs in `<output_dir>/<experiment_name>/<labels>`, e.g. `results/rf/event_forecast_w3`. `--list` prints the runs and `--index i` runs only run `i`; submitted with `sbatch --array=0-N slurm/train_random_forest.sh <config>` (or `train_cnn.sh`), each array task trains one run.

Configs are validated by the Pydantic models in `src/pyrocast/config.py`. Each run writes `config.yaml`, `metrics.json` (mean and standard deviation of the per-fold AUC, pooled AUC, AUC by NRL state at the input hour) and `predictions.csv` (out-of-fold predictions) to `<output_dir>/<experiment_name>/`. A smoke test can be run by setting the data max_events to be small.


## Causal drivers (ICP)

[`src/pyrocast/icp/icp.py`](src/pyrocast/icp/icp.py) implements invariant causal prediction (ICP), the method of Díaz Salas-Porras et al. (2022). ICP looks for the variables whose relationship with pyroCb occurrence stays the same across environments: if a set of variables S holds the direct causes of the label Y, then once X_S is known, the environment E should tell us nothing more about Y.

As for the forecast models, the ICP code is general and a config chooses what it runs. The paper's study is just one config:

```bash
pyrocast-icp --config configs/icp_smoke.yaml          # quick check: 800 events, 8 variables
pyrocast-icp --config configs/paper/icp.yaml          # the paper's study; or: sbatch slurm/paper_icp.sh [config]
```

**Data.** Samples follow `mode` (the paper uses `forecast`: inputs at t, pyroCb flag at t + 6h). `model.variables` picks the candidate variables from the 28 in `ICP_VARIABLES`: the 6 channels, the 17 continuous ERA5 variables, the wind speeds `uv10` and `uv250`, altitude `alt`, and the vegetation types `typeH` and `typeL`. Leave it out to use all of them. Each variable is a block of features: the 11 summary statistics used by the random forest, or, for `typeH` and `typeL`, the fraction of pixels of each type code. `model.n_type_codes` keeps only the most common codes (all 21 are kept otherwise). `alt` is computed from `data.elevation_path`, which is needed only when `alt` is a candidate. The environment E is chosen from wildfire longitude, latitude and observation date as a fractional year (`model.environment`).

**Conditional independence test.** To test Y ⫫ E | X_S for a subset S (`ConditionalIndependenceTest`), the code trains two random forests, one on X_S and one on (X_S, E), and gets out-of-fold predictions from both with folds grouped by wildfire (`split`). It then compares their AUCs with DeLong's test for correlated AUCs. The one-tailed p-value tests the null hypothesis "adding E does not improve the AUC", and S is accepted when p > `alpha`. Results are cached by subset, so each subset is tested only once across all stages.

**Stages.** `model.stages` lists the stages to run (default `[greedy, exhaustive, clusters]`), and each one is saved to a JSON file in the run directory:

| Stage | File | What it does |
|---|---|---|
| `greedy` | `greedy.json` | Starts from all the candidate variables. At each step it removes the variable whose removal gives the largest p-value, until one variable is left. The greedy causal set is the variables still in when the test first rejects at `alpha`. |
| `exhaustive` | `exhaustive.json` | Tests every subset of at least `min_subset_size` of `exhaustive_variables`, or, if that is not set, of the last `n_exhaustive` variables in the greedy order. Reports the accepted subsets, their intersection, and their defining sets: the minimal sets of variables that intersect every accepted set (Heinze-Deml et al., 2018). |
| `clusters` | `clusters.json` | Estimates the normalised HSIC between every pair of the same variables on `hsic_samples` random observations, and groups each variable with the others whose HSIC is at least `hsic_threshold`. It then runs exhaustive ICP on unions of at least `min_subset_size` clusters, so that strongly dependent variables are kept or dropped together. |
| `validation` | `validation.json` | After each greedy step, trains forests with `validation_n_estimators` trees on the variables left and reports their event-CV and spatial-CV AUC. |

`validation` needs `greedy`, and so do `exhaustive` and `clusters` unless `exhaustive_variables` is set. Every test is also appended to `icp_tests.jsonl`, and finished stages are reloaded rather than recomputed, so a resubmitted job picks up where it stopped. Each test and each stage carries a fingerprint of the data and settings it was computed from (the stage's is in `<stage>.fingerprint`). Cached tests with another fingerprint are recomputed, and a saved stage with another fingerprint is refused, so change `experiment_name` when you change the variables, the data or the ICP settings. Stage files from runs before fingerprints were added are refused too: delete them, or rerun under a new `experiment_name`. `metrics.json` summarises the sample counts, the full-set test and the results of each stage that ran. [`examples/icp.ipynb`](examples/icp.ipynb) reads a finished run and plots each stage.

## Papers

The repository contains the code for

* Tazi et al. (2022), [Pyrocast: a Machine Learning Pipeline to Forecast Pyrocumulonimbus (PyroCb) Clouds](https://arxiv.org/abs/2211.13052): Table 1 (event cross-validation), Table 3 (spatial cross-validation) and Figure 1 (AUC by NRL state), for the random forest, CNN and AE-CNN on the `gs`, `w3`, `gs+w3`, `w19` and `gs+w19` input sets.
* Díaz Salas-Porras et al. (2022), [Identifying the Causes of Pyrocumulonimbus (PyroCb)](https://arxiv.org/abs/2211.08883): greedy ICP (Figure 2) and its validation (Figure 3), exhaustive ICP, and ICP on HSIC clusters of variables (Appendix A.2, Figure 4).

However, the papers are not themselves reproducible due to missing seeds. 

`configs/paper/rf.yaml` (28 runs) and `configs/paper/cnn.yaml` (32 CNN and AE-CNN runs) sweep the tasks, input sets and cross-validation schemes of both tables; `configs/paper/icp.yaml` is the ICP study.

`pyrocast-icp --config configs/paper/icp.yaml` runs the ICP study on its own (see [The paper's study](#causal-drivers-icp)).

Both papers train on North America and Australia only (`data.countries`). Implementation choices where the papers are not specific:

* Folds group observations by GlobFire wildfire (`wildfire_id` in `pyrocb_events.csv`; pyroCb events without a match form their own wildfire), as in the original code. Event CV assigns shuffled wildfires to folds in turn; spatial CV runs k-means on standardised wildfire latitude and longitude.
* The CNN follows the original code: six 3x3 (last 6x6) convolutions with 16 to 512 channels, max pooling, fully connected layers to a 16-dimensional hidden layer with 25% dropout, and a linear layer to two classes. Inputs are standardised per channel with training-fold statistics. The AE-CNN pretrains the encoder for 40 epochs with a mirror decoder (MSE), then trains the classifier for 5 epochs.
* ICP: the 28 candidate variables are the 6 channels, the 17 continuous ERA5 variables, the wind speeds `uv10` and `uv250`, altitude, and the vegetation types `typeH` and `typeL` (fractions of pixels of their 4 and 6 most common type codes), 296 features in all. Altitude is computed from `data.elevation_path`, a 0.25° grid derived from 5-minute ETOPO5 elevation data (see [Elevation](#elevation)), over the 200 km box around each wildfire. The environment is the wildfire longitude, latitude and observation date. DeLong's test uses the standard estimator with ties counted as one half. Defining sets are the minimal sets intersecting every accepted set.

Several pyroCb events of the same wildfire share its imagery: their daily pieces cover the same location and hours with identical cubes. Each such scene is used once (the event with the lowest pyroCb id), which gives 6,971 forecast samples (1,317 positive) from 85 wildfires, against 6,919 (1,167) from 83 in the papers. The exact event-CV folds of the papers cannot be rebuilt: the original code assigned the 83 wildfires to folds in blocks of 17 by their order in an intermediate file (`Himawari_lazyload_dataset_keys_prediction_v1.pkl`), whose order came from an unordered BigQuery query, and neither that file nor the saved fold table (`seg_base_v0.pkl`) has been found. The original spatial CV ran k-means (`random_state=0`) on standardised satellite (GOES or Himawari), longitude and latitude, giving clusters of 12, 20, 19, 20 and 12 wildfires; here it uses latitude and longitude only. The HSIC clusters depend on the random sample of 100 observations used to estimate HSIC, which the original code did not seed.

> [!WARNING]
> **Not all published results are currently reproduced.** `pyrocast-paper-report` puts each result next to the published value. Known differences from the original setup are the sample counts above, the fold assignment, the unseeded HSIC sample, and the elevation grid (rebuilt from ETOPO5). The causes of the mismatches below have not been identified.
>
> **Pyrocast forecast models.** With event cross-validation, the random forest matches the paper to within 0.02 AUC in every task and input set. The CNN and AE-CNN forecasts score higher than published, most of all on imagery alone (CNN 0.78 against 0.55 AUC). With spatial cross-validation, the random forest forecasts score 0.03 to 0.11 AUC lower than published (e.g. `gs+w19` 0.71 against 0.77), and detection from `w19` scores 0.77 against 0.93.
>
> **ICP.** As in Díaz Salas-Porras et al. (2022), altitude is the last variable left by the greedy ICP and the exhaustive ICP intersection is empty, but the other results differ: the greedy causal set is {`uv250`, altitude} against {`sshf`, `r850`, `v`, `ch6`, `cape`, altitude}, the exhaustive ICP accepts 37 of 232 subsets against 60, and the HSIC-cluster intersection is {`cvh`, altitude} against {`z`, `uv10`, altitude, `sshf`}. These results are sensitive to the elevation grid.

