# Changelog

All notable changes to **FM4UES-playground** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Review pass of all 8 notebooks, READMEs, website and shared code (2026-11-28). Text-only fixes; no notebook was re-executed. Remaining items that need a re-run or author decision are listed in [`docs/to_review.md`](docs/to_review.md#5-open-items-from-the-2026-11-28-review).

### Added
- **Recent hold-out notebook** [`02b_recent_holdout_solar.ipynb`](module1_timeseries/02b_recent_holdout_solar.ipynb): German solar PV on 1 June – 26 November 2026 (after every model's release) from Energy-Charts, issued 12:00 UTC the day before, with no / archived-forecast (Open-Meteo Previous Runs) / measured weather and capacity-scaled Ridge and LightGBM. Real weather forecasts keep 92–97% of the weather benefit; Chronos-2 + forecast weather (11.2% nMAE) still leads LightGBM (12.0%); the FM-vs-LightGBM ranking matches 2019. Results in the Module 1 README, `module1.html` (new *Recent hold-out* section), the Benchmarks Hub (table 1b) and [`m1_recent_holdout.png`](docs/assets/img/m1_recent_holdout.png).
- [`scripts/run_notebooks.py`](scripts/run_notebooks.py) now runs 9 notebooks and checks the Energy-Charts and Open-Meteo Previous Runs endpoints; [`scripts/build_benchmark_summary.py`](scripts/build_benchmark_summary.py) renders the hold-out table.

### Changed
- **Module 4 re-run** ([`01_gridfm_genco.ipynb`](module4_grid/01_gridfm_genco.ipynb), 2026-11-30): GENCO is now timed both forward-only and **end-to-end** (raw tables → graph construction → GPU → host), with `batch=1` and `batch=32` timed the same way. 118-bus AC-OPF speedup vs the classical solver is `54×` forward-only but `11×` end-to-end (was reported as `47.6×`); 30-bus `12×` / `2.6×`. Accuracy and violation metrics are unchanged. Updated in the Module 4 README, `module4.html`, home page, playbook and Benchmarks Hub (now 26.29 Wh GPU / 109.28 Wh total across 9 notebooks).
- Module 4 adds Table 2b and a diagnostic cell: the `204.9 MW` worst nodal mismatch is on the **slack bus** and comes from angle errors (slack bus = 0.85% of nodes but 38% of nodes above 10 MW); signed cost gap and ground-truth checks are now printed.
- Module 4 checks: out-of-service generators and outaged branches are asserted to be removed before inference (they already were); the `Qg` limit check uses in-service units only (result unchanged); Hub file listing falls back to the local cache so cached runs work offline; `torchaudio==2.11.1` pinned in [`requirements-extras/gridfm.txt`](requirements-extras/gridfm.txt); figure legend no longer covers bars and costs are labelled `$/h`.

### Fixed
- **Licence:** Qwen2.5-VL-3B-Instruct is *Qwen Research (non-commercial)*, not Apache-2.0 (notebook 03 card, results JSON, Benchmarks Hub, playbook, `module3.html`). Module 4 GridFM datasets are Apache-2.0, not CC-BY-4.0.
- **Broken links on GitHub Pages:** Benchmarks Hub CSV download buttons and the Module 4 README link pointed outside `docs/` (404); Module 3/4 notebook buttons now point to `blob/main/` instead of `blob/module1-local-gpu/`.
- **Wrong numbers and claims in text:** VLM-vs-probe energy gap is ~140–650× (was "300–500×", now computed in [`scripts/build_benchmark_summary.py`](scripts/build_benchmark_summary.py)); GENCO batch=1 latency is 71–74 ms (was "~15–25 ms") and batching does not beat Newton-Raphson on 30-bus PF (0.4×); classical 118-bus AC-OPF is 161.8 ms (was "~153 ms"); Chronos-Bolt, not Chronos-2 + weather, has the best-calibrated 80% interval; Chicago has 77 community areas (was "121"); BLIP has 224 M parameters (was "247 M"); RemoteCLIP is the weakest backbone on rooftop PV (text claimed the opposite); solar "top-ramp days" are the sunniest, not the cloudiest, days; CodeCarbon 3.x models RAM per DIMM (~5 W each, 42 W here), not "~3 W per 8 GB"; plus rounding fixes across READMEs and `docs/*.html`.
- **Missing caveats added:** perfect-foresight (measured/reanalysis) weather inputs and pretraining-overlap of 2016–2020 public energy data (Module 1); synthetic EPC/bill cards as an upper bound (Module 3); signed OPF cost gaps showing infeasible predictions are *cheaper* than the true optimum, and speedup-fairness notes (Module 4); interpretation paragraphs for previously unexplained results (precision sweep, stock bias, split table, scaling curve).
- **Dependencies:** pinned `torch-scatter==2.1.2` and `torch-geometric==2.8.1` in [`requirements-extras/gridfm.txt`](requirements-extras/gridfm.txt) and the CUDA 12.8 `torchvision` build in [`requirements-extras/multimodal.txt`](requirements-extras/multimodal.txt) (verified with `pip install --dry-run` against the tested environment); setup notes for the extras added to every benchmark notebook.
- **Site:** home page runtime and download-size figures corrected (benchmark notebooks take ~2–8 min; ~5 GB core / ~17 GB total model weights; ~0.5 GB data).

## [0.2.0] - 2026-11-19

Major expansion across Phases 1–4 adding operational/energy telemetry, multi-model energy-domain benchmarks, power-grid foundation models, geospatial/VLM evaluation, and a generated Benchmarks Hub.

### Added
- **Version & review tracking:** [`VERSION`](VERSION) (`0.2.0`), `fm4ues.__version__`, [`CHANGELOG.md`](CHANGELOG.md), and the post-expansion review checklist [`docs/to_review.md`](docs/to_review.md).
- **Shared profiling & UES metrics package ([`fm4ues/`](fm4ues/__init__.py)):**
  - `RunProfiler` / `inspect_model()` in [`fm4ues/profiler.py`](fm4ues/profiler.py) combining 50 ms `nvidia-ml-py` per-step GPU telemetry (power, Joules/Wh, peak VRAM/RAM, FLOPs, hardware tier) with whole-notebook offline `codecarbon` estimates and CO₂e across CH (30 g/kWh), EU (230 g/kWh), and US (380 g/kWh).
  - Domain evaluation helpers in [`fm4ues/metrics.py`](fm4ues/metrics.py) (Peak-5% MAE, Ramp MAE, CRPS, Winkler score, floor-area-weighted stock energy bias, UES class F1).
- **Optional dependency isolation ([`requirements-extras/`](requirements-extras/)):** separate `tsfm.txt`, `tabular.txt`, `gridfm.txt`, and `multimodal.txt` files so the core environment stays lean.
- **New benchmark & domain notebooks:**
  - Module 1 [`02_tsfm_benchmark_energy.ipynb`](module1_timeseries/02_tsfm_benchmark_energy.ipynb): Swiss demand + German solar PV across Chronos-Bolt, Chronos-2 (+/- weather), TimesFM 2.5 (200M), TiRex (35M xLSTM), LightGBM, and Ridge.
  - Module 2 [`02_tabular_fms_comparison.ipynb`](module2_tabular/02_tabular_fms_comparison.ipynb): Chicago 2021–2022 EUI across TabPFN v2, TabICLv2, LightGBM, CatBoost, XGBoost, and Linear regression (random CV, 80% calibration, temporal repeat vs. unseen split, spatial `community_area` holdout, `n = 50–2,000` curve).
  - Module 4 [`01_gridfm_genco.ipynb`](module4_grid/01_gridfm_genco.ipynb): Physics-aware GENCO Base (`GNS_heterogeneous`, Apache-2.0) on held-out IEEE 30-bus & 118-bus AC Power Flow (`N-1`) and AC-OPF (`N-k`) contingencies vs. DC approximations and classical solver runtimes (`47.6×` batched speedup vs. AC-OPF on 118-bus, alongside soft thermal/`Qg`/`|ΔP|` feasibility caveats).
  - Module 3 [`02_geospatial_energy_fms.ipynb`](module3_multimodal/02_geospatial_energy_fms.ipynb): CLIP ViT-B/32, SigLIP 2 Base, RemoteCLIP ViT-B/32, and SatlasPretrain Swin-V2-Base on EuroSAT (zero-shot, linear probe, `5/10/50/150`-shot curves, UES class F1) and 20 cm IGN BD ORTHO rooftop PV detection.
  - Module 3 [`03_vlm_and_multimodal_fusion.ipynb`](module3_multimodal/03_vlm_and_multimodal_fusion.ipynb): BLIP base vs. SmolVLM-500M-Instruct vs. Qwen2.5-VL-3B-Instruct on rooftop PV JSON inspection and EPC/utility bill OCR (60 fields), plus 5-fold CV Chicago aerial + tabular fusion.
- **Automation, structured exports & Benchmarks Hub:**
  - [`scripts/run_notebooks.py`](scripts/run_notebooks.py) (`--smoke`, `--audit-only`, `--check-urls`, `--all`) and [`scripts/build_benchmark_summary.py`](scripts/build_benchmark_summary.py).
  - Exported JSON logs for all 8 notebooks in [`benchmarks/results/`](benchmarks/results/), rolled up into [`benchmarks/summary_models.csv`](benchmarks/summary_models.csv), [`benchmarks/summary_steps.csv`](benchmarks/summary_steps.csv), [`benchmarks/summary_energy.csv`](benchmarks/summary_energy.csv), [`docs/assets/img/benchmarks_pareto.png`](docs/assets/img/benchmarks_pareto.png), and [`docs/benchmarks.html`](docs/benchmarks.html).

### Changed
- Retrofitted [`01_demand_forecasting.ipynb`](module1_timeseries/01_demand_forecasting.ipynb) (including `fp32` / `bf16` / `fp16` precision sweep), [`01_tabular_intro.ipynb`](module2_tabular/01_tabular_intro.ipynb), and [`01_encoder_decoder.ipynb`](module3_multimodal/01_encoder_decoder.ipynb) with `fm4ues` instrumentation and JSON exports.
- Updated [`README.md`](README.md), module READMEs, and the GitHub Pages site (`docs/*.html`) with Module 4, Benchmarks Hub navigation, operational/energy tables, and a site-wide `v0.2.0` release badge.
- Merged `module1-local-gpu` into `main` so GitHub Pages reflects the complete 4-module, 8-notebook playground.

## [0.1.0] - 2026-11-18

Initial baseline playground and GitHub Pages walkthrough (`411384b`).

### Added
- Core three-module local-GPU notebooks: [`01_demand_forecasting.ipynb`](module1_timeseries/01_demand_forecasting.ipynb), [`01_tabular_intro.ipynb`](module2_tabular/01_tabular_intro.ipynb), and [`01_encoder_decoder.ipynb`](module3_multimodal/01_encoder_decoder.ipynb).
- Initial GitHub Pages documentation site under `docs/` (`index.html`, `module1.html`, `module2.html`, `module3.html`, `playbook.html`).

---

## Versioning & Release Workflow

1. Update [`VERSION`](VERSION) (using `MAJOR.MINOR.PATCH`).
2. Add the new release entry in [`CHANGELOG.md`](CHANGELOG.md) and update the header version badge across `docs/*.html` (`index.html`, `module1.html`–`module4.html`, `playbook.html`) and the shields.io badge on line 1 of [`README.md`](README.md).
3. Re-generate `docs/benchmarks.html` (`python scripts/build_benchmark_summary.py`) so it embeds the new `VERSION` in its header/footer, re-run verification (`python scripts/run_notebooks.py --smoke` and `python scripts/run_notebooks.py --audit-only`), commit, push to `main`, create an annotated tag (`git tag -a vX.Y.Z -m "..."`), and push the tag (`git push origin vX.Y.Z`).
