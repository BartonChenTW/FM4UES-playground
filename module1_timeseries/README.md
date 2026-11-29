# Module 1: Time-Series Foundation Models

**Goal:** Forecast Swiss hourly electricity demand one day ahead with pretrained time-series foundation models (FMs), without training them on our data ("zero-shot"), test whether weather data improves the forecast, and profile the operational and GPU energy cost (including `fp32` vs. `bf16`/`fp16`).

## Notebooks

1. **[`01_demand_forecasting.ipynb`](01_demand_forecasting.ipynb)** — beginner walkthrough:
   - What a time-series FM is (context, horizon, quantiles, covariates).
   - Swiss hourly load (2016–2020) and Open-Meteo weather.
   - Simple baselines vs. **Chronos-Bolt** and **Chronos-2** (with and without weather).
   - Full-year 2019 metrics, `fp32` vs. `bf16` vs. `fp16` precision trade-off, and NVML/CodeCarbon energy summary.
2. **[`02_tsfm_benchmark_energy.ipynb`](02_tsfm_benchmark_energy.ipynb)** — multi-architecture energy benchmark (first install the extras in [`requirements-extras/tsfm.txt`](../requirements-extras/tsfm.txt): `pip install -r requirements-extras/tsfm.txt` from the repository root):
   - Contrasts **Swiss electricity load** against **German solar PV generation** (`DE_solar_generation_actual`, zero at night and irradiance-driven).
   - Compares **Last week**, trained **Ridge** and **LightGBM** (+ weather & lags), **Chronos-Bolt**, **Chronos-2**, Google **TimesFM 2.5 (200M)**, and NX-AI **TiRex (35M xLSTM)**.
   - Reports Peak-5% / Daytime MAE, Ramp MAE, 80% coverage, Winkler score, 3-quantile CRPS, stylized hourly imbalance cost, peak VRAM, and GPU Joules.
3. **[`02b_recent_holdout_solar.ipynb`](02b_recent_holdout_solar.ipynb)** — recent hold-out test for German solar PV (same extras as Notebook 02, no API keys):
   - Tests on **1 June – 26 November 2026**, after every model's release, with data from [Energy-Charts](https://energy-charts.info) (Fraunhofer ISE).
   - Issues each forecast at **12:00 UTC the day before** (12–35 h ahead) and compares **no weather**, **archived weather forecasts** (Open-Meteo Previous Runs API) and **measured weather** (upper bound).
   - Capacity-scales the trained baselines so a fast-growing PV fleet does not handicap them, and compares the ranking with the 2019 results.

## Data

| Dataset | Source | Licence |
| :--- | :--- | :--- |
| Swiss hourly load (`CH_load_actual_entsoe_transparency`) | [Open Power System Data – Time series, 2020-10-06](https://data.open-power-system-data.org/time_series/2020-10-06) (from ENTSO-E Transparency Platform) | See the OPSD page; ENTSO-E data terms apply |
| Hourly temperature and shortwave radiation | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | CC BY 4.0 |

Both are downloaded automatically on the first run into `data/cache/`.

## Results (all 365 days of 2019, day-ahead, 24 h horizon)

| Model | MAE (MW) | MAPE (%) | Peak-5% MAE (MW) | Ramp MAE (MW/h) | 80% coverage (%) | Winkler score (MW) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Last week (baseline) | 401.9 | 6.4 | 328.1 | 168.4 | – | – |
| Yesterday (baseline) | 395.0 | 6.2 | 386.2 | 174.9 | – | – |
| Chronos-Bolt (base) | 254.5 | 4.0 | 171.9 | 131.2 | 78.5 | 1,208.6 |
| Chronos-2 | 247.3 | 3.9 | 185.7 | 125.7 | 77.4 | 1,157.8 |
| **Chronos-2 + weather** | **242.0** | **3.8** | **170.5** | 126.7 | 76.6 | **1,147.7** |

Adding weather reduces overall MAPE only slightly (3.9% → 3.8%), but cuts **Peak-5% MAE** from 185.7 MW to 170.5 MW during the highest-demand hours (univariate Chronos-Bolt already reaches 171.9 MW). Note that future weather is *measured* weather (a perfect forecast), so the weather gain is an upper bound.

## Model cards & precision trade-off

| Model | Params (M) | Precision | Disk (MB) | Peak VRAM (GB) | Min Hardware | Licence | Limits |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| Chronos-Bolt (base) | 205.3 | `float32` | 821.2 | 4.92 | `GPU <= 8 GB` | Apache-2.0 | Context <= 2,048 steps, univariate only |
| Chronos-2 | 119.5 | `float32` | 477.9 | 2.31 | `GPU <= 4 GB` | Apache-2.0 | Supports past & known-future covariates |

Running **Chronos-Bolt (base)** across all 365 days in full and half precision on an NVIDIA Quadro RTX 6000 (Turing SM 7.5):

| Precision | MAE (MW) | MAPE (%) | Peak VRAM (GB) | Time (s) | Avg Power (W) | GPU Energy (J) | mJ / day |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 254.5 | 4.00 | 4.92 | 1.07 | 183.9 | 197.6 | 541.4 |
| `bf16` | 254.4 | 4.00 | 2.76 | 1.85 | 178.2 | 329.7 | 903.3 |
| **`fp16`** | **254.5** | **4.00** | **2.59** | **0.86** | **89.9** | **80.3** | **219.9** |

`fp16` cuts peak VRAM nearly in half and uses **2.5× less GPU energy** than `fp32` with identical forecast accuracy. `bf16` is slower and consumes more energy here because Turing (SM 7.5) emulates `bfloat16`, whereas Ampere and newer GPUs (SM 8.0+) accelerate `bf16` natively, so there expect `bf16` to run about as fast as `fp16`.

## Measured runtime & energy

Measured on 2026-11-19 on a Windows Server 2022 workstation: NVIDIA Quadro RTX 6000 (24 GB, 260 W TDP), driver 581.15, PyTorch 2.11.0+cu128, `chronos-forecasting 2.3.2`, repeat run with data and weights cached.

| Step | Time (s) | Peak VRAM (GB) | Avg Power (W) | GPU Energy (J) | mJ / day |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1–3. Load data & baselines | 0.1 | 0.00 | 40.6 | 3.5 | 0.9 |
| 4. Load Chronos-Bolt | 2.2 | 0.82 | 52.4 | 113.0 | – |
| 5. Chronos-Bolt: forecast 365 days (`fp32`) | 1.4 | 4.92 | 157.4 | 214.3 | 587.3 |
| 6. Load Chronos-2 | 1.4 | 0.49 | 74.6 | 105.4 | – |
| 7. Chronos-2 (demand only): 365 days | 2.1 | 2.29 | 161.5 | 344.3 | 943.4 |
| 8. Chronos-2 + weather: 365 days | 5.3 | 2.31 | 220.6 | 1,172.1 | 3,211.2 |
| 9. Precision sweep (`fp32` + `bf16` + `fp16`) | 3.8 | 4.92 | – | 607.6 | – |
| **Total (profiled steps, NVML GPU)** | **16.2** | **4.92** | **157.9** | **2,560.3** | – |

| Telemetry Scope | Duration (s) | GPU (Wh) | CPU + RAM (Wh, modeled) | Total (Wh) | CO₂ CH 30 g/kWh (mg) | CO₂ EU 230 g/kWh (mg) | CO₂ US 380 g/kWh (mg) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Profiled steps (GPU only, NVML 50 ms) | 16.2 | 0.711 | – | 0.711 | 21.3 | 163.6 | 270.3 |
| Whole notebook (CodeCarbon offline) | 34.8 | 0.879 | 1.388 | 2.267 | 68.0 | 521.4 | 861.4 |

Structured machine-readable metrics and step logs are saved to [`benchmarks/results/module1_timeseries_01_demand_forecasting.json`](../benchmarks/results/module1_timeseries_01_demand_forecasting.json), [`benchmarks/results/module1_timeseries_02_tsfm_benchmark_energy.json`](../benchmarks/results/module1_timeseries_02_tsfm_benchmark_energy.json), and `data/cache/module1_timeseries_runtime.csv`.

## Multi-architecture benchmark summary (`02_tsfm_benchmark_energy.ipynb`, 365 days of 2019)

| Model | Load MAE (MW) | Load CRPS (MW) | Solar MAE (MW) | Solar nMAE (%) | Peak VRAM (GB) | Load GPU Energy (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Last week (baseline) | 401.9 | – | 1,694.0 | 35.4 | – | – |
| Ridge (+ weather & lags) | 303.4 | – | 781.6 | 16.3 | – | – |
| LightGBM (+ weather & lags) | 268.0 | 183.8 | 681.1 | 14.2 | – | – |
| TimesFM 2.5 (200M) | 264.1 | 170.6 | 1,318.6 | 27.6 | 2.53 | 749.9 |
| TiRex (35M xLSTM) | 254.6 | 164.0 | 1,091.5 | 22.8 | 0.30 | 462.7 |
| Chronos-Bolt (base) | 254.5 | 165.4 | 1,061.6 | 22.2 | 4.92 | 216.3 |
| Chronos-2 (univariate) | 247.3 | 159.6 | 1,085.0 | 22.7 | 2.29 | 356.6 |
| **Chronos-2 + weather** | **242.0** | **157.2** | **545.5** | **11.4** | **2.31** | **1,150.7** |

Zero-shot univariate FMs beat LightGBM on smooth national load (yearly MAE), but on irradiance-driven **Solar PV** both **LightGBM** and linear **Ridge** (+ weather & lags) outperform every univariate FM by 26–48%, while **Chronos-2 + weather** cuts error in half (`545.5 MW`). Weather-aware models receive *measured* weather (a perfect forecast), so their gains are an upper bound, and the 2019 test year predates the FMs' pretraining cut-off, so zero-shot scores may be optimistic. Full benchmark run: `2.618 Wh` NVML GPU (`9,425 J`, `156.6 s`) / `13.814 Wh` CodeCarbon offline (`163.4 s`).

## Recent hold-out: German solar PV in 2026 (`02b_recent_holdout_solar.ipynb`)

179 day-ahead forecasts (1 June – 26 November 2026), issued 12:00 UTC the day before. nMAE = MAE as % of mean output (11,677 MW).

| Model | No weather | Forecast weather | Measured weather (upper bound) |
| :--- | ---: | ---: | ---: |
| LightGBM (capacity-scaled) | 21.8% | 12.0% | 11.7% |
| **Chronos-2** | 20.8% | **11.2%** | **10.3%** |
| Chronos-Bolt / TimesFM 2.5 / TiRex | 19.2% / 19.9% / 20.5% | – | – |

- **Perfect weather was a small effect here:** archived forecasts keep 92–97% of the weather benefit (+0.3 to +0.9 points nMAE). On the 20 days with the worst weather forecast, Chronos-2 goes from 10.6% to 13.2%.
- **The 2019 ranking holds on unseen data:** relative to LightGBM, the univariate FMs sit at 1.6–1.9× in 2019 and 1.6–1.8× in 2026; Chronos-2 + weather moves from 0.80× to 0.88×. No sign of a large pretraining advantage in 2019.
- **Fleet growth breaks unscaled trained models:** without capacity scaling LightGBM under-forecasts total energy by 17.9% (20.0% nMAE). Divide by installed capacity (or a proxy) before training.
- Single run, 179 days: differences below about one point should not be over-read. Run: `1.8 Wh` NVML GPU / `16.3 Wh` CodeCarbon offline (`176 s`).
