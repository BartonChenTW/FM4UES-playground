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
4. **[`03_single_building_benchmark.ipynb`](03_single_building_benchmark.ipynb)** — single-building electricity benchmark (`OPSD Household Data`, Konstanz):
   - Evaluates 3 contrasting single buildings (`Residential5`, `Residential4`, `Industrial1`) across all **365 days** (`2016-10-01` to `2017-09-30`) using `Last week`, `Ridge`, `LightGBM`, `Chronos-Bolt`, `Chronos-2` (univariate, measured weather, and AR(1) noisy NWP sensitivity), `TimesFM 2.5`, and `TiRex`.
   - Tests how zero-shot error and weather gains scale down from national aggregates (`~4%`) to single buildings (`11–42%`).
5. **[`04_multicarrier_hub_dispatch.ipynb`](04_multicarrier_hub_dispatch.ipynb)** — multi-carrier district energy hub dispatch chain (`OPSD DE_KN_residential1` ×50 + HiGHS two-stage LP):
   - Chains day-ahead forecasts of electricity load, heat-pump-derived thermal demand, and rooftop PV (`365 days`, `2016-03-12` to `2017-03-11`) through a rolling two-stage hub LP (heat pump, backup gas boiler, battery, thermal tank).
   - Isolates **cross-carrier error spillover** (heat-only vs. electricity/PV-only forecast error) and **storage buffering**.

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

## Single-building electricity benchmark (`03_single_building_benchmark.ipynb`, 365 days, `2016-10`–`2017-09`)

| Model | Residential5 nMAE (%) / Peak MAE (kW) | Residential4 nMAE (%) / Peak MAE (kW) | Industrial1 nMAE (%) / Peak MAE (kW) | Res5 / Res4 / Ind1 CRPS (kW) |
| :--- | ---: | ---: | ---: | ---: |
| Last week | 59.7 / **0.604** | 54.5 / **1.119** | 17.6 / 13.57 | – |
| Ridge (+ weather & lags) | 46.1 / 0.620 | 42.2 / 1.203 | 18.8 / 11.95 | – |
| LightGBM (+ weather & lags) | 43.4 / 0.636 | 38.5 / 1.477 | 18.8 / 11.24 | 0.094 / 0.145 / 4.31 |
| TimesFM 2.5 (200M) | 41.6 / 0.653 | 37.3 / 1.180 | 11.9 / 7.71 | 0.089 / 0.132 / 2.67 |
| TiRex (35M xLSTM) | 41.4 / 0.657 | 36.1 / 1.135 | 12.0 / 8.83 | 0.087 / 0.126 / 2.69 |
| Chronos-Bolt (base) | 41.3 / 0.655 | 36.2 / 1.151 | 11.8 / 7.47 | 0.088 / 0.126 / 2.64 |
| Chronos-2 (univariate) | **41.1** / 0.639 | 36.1 / 1.153 | 11.6 / 7.56 | **0.087** / 0.125 / 2.61 |
| **Chronos-2 + weather** | 41.4 / 0.652 | **35.5** / 1.179 | **11.4** / **6.81** | **0.087** / **0.122** / **2.56** |
| Chronos-2 + noisy weather | 41.5 / 0.652 | 35.9 / 1.159 | 11.5 / 6.82 | 0.088 / 0.124 / 2.60 |

Zooming from Swiss national load (`3.8–4.2%` nMAE) to individual meters multiplies normalised error ~3× on `Industrial1` (`11.4–12.0%`) and ~9–11× on single dwellings (`Residential4` `35.5–37.3%`, `Residential5` `41.1–41.6%`). On single dwellings, median FM forecasts slightly trail `Last week` on Peak-5% MAE, and weather covariates add zero lift without electric heating (`Residential5`). Run: `3.66 Wh` NVML GPU (`13,162 J`, `76.7 s`) / `5.42 Wh` CodeCarbon offline (`82.8 s`).

## Multi-carrier energy hub dispatch (`04_multicarrier_hub_dispatch.ipynb`, 50 dwellings, 365 days)

| Model | Elec / Heat / PV MAE (kW) | Total Cost (EUR/yr) | Regret vs Oracle (EUR/yr) | RT Imbalance (MWh) | Gas / HP Heat (MWh_th) | No-Storage Regret (EUR/yr) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oracle (perfect foresight)** | 0 / 0 / 0 | **32,706** | **0** | 0.0 | 104.5 / 622.4 | 0 (cost 42,176) |
| **LightGBM (+ weather & lags)** | 8.73 / 28.69 / **19.28** | **50,973** | **+18,267** (+55.9%) | 140.7 | 194.7 / 527.3 | +27,398 |
| Chronos-2 + weather | 8.21 / **27.39** / 19.97 | 53,931 | +21,225 (+64.9%) | **137.9** | 242.4 / 477.2 | +30,392 |
| Chronos-Bolt (base) | 8.28 / 29.09 / 24.19 | 58,280 | +25,574 (+78.2%) | 173.6 | 259.1 / 459.9 | +35,357 |
| Chronos-2 (univariate) | **8.15** / 28.29 / 26.21 | 62,091 | +29,385 (+89.8%) | 189.8 | 268.3 / 449.7 | +38,873 |
| Last week | 12.16 / 39.90 / 31.71 | 63,362 | +30,656 (+93.7%) | 253.2 | 203.7 / 517.0 | +43,887 |

- **Accuracy–cost split across carriers:** `Chronos-2 + weather` produces slightly less total real-time imbalance (`137.9` vs. `140.7 MWh/yr`) and lower electricity and heat MAE than `LightGBM`, yet costs **`+2,958 EUR/yr` more** because `LightGBM`'s slightly better PV timing (`19.28` vs. `19.97 kW`) shifts less winter heating from the heat pump onto the backup gas boiler (`194.7` vs. `242.4 MWh_th`).
- **Cross-carrier spillover & storage buffering:** Heat-forecast errors alone cause **`3,158 EUR/yr`** of hub regret for `Chronos-2 + weather` (`14.5%` of component sum; `3,305 EUR/yr` for `LightGBM`) by mis-scheduling heat-pump electricity draw, and adding a `250 kWh` battery + `600 kWh_th` thermal tank absorbs **`24.4–33.3%`** of total forecast-error regret (`30.2%` for `Chronos-2 + weather`). Run: `1.88 Wh` NVML GPU (`6,783 J`, `140.2 s`) / `4.61 Wh` CodeCarbon offline (`145.5 s`).
