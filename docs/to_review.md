# Review Checklist (`v0.2.0` -> Next Release)

> **Status:** All four expansion phases are published live on [`main`](https://github.com/BartonChenTW/FM4UES-playground/tree/main) and the [GitHub Pages website](https://bartonchentw.github.io/FM4UES-playground/) as [`v0.2.0`](https://github.com/BartonChenTW/FM4UES-playground/releases/tag/v0.2.0).
> **Why this file exists:** The automated benchmark runs and HTML/JSON pipelines passed, while the **notebooks, pedagogical pacing, and narrative framing still need an author review pass** before cutting `v0.3.0` (or `v1.0.0`). Check items off as you review or refine each notebook.
> **Review pass 2026-11-28:** Delegated review completed by Claude (Claude Code) on behalf of the author — every item below was checked against committed outputs and `benchmarks/results/*.json`, text errors were fixed in markdown cells / READMEs / `docs/*.html`, and anything that needs a notebook re-run or an author decision is listed in [Section 5](#5-open-items-from-the-2026-11-28-review). No code cells were re-executed.

---

## 1. Notebooks to Review (Modules 1–4)

### Module 1 — Time-Series Foundation Models
- [x] [`module1_timeseries/01_demand_forecasting.ipynb`](../module1_timeseries/01_demand_forecasting.ipynb) · *Status: Updated in Phase 1* · ([Module 1 README](../module1_timeseries/README.md) · [Website page](module1.html))
  - Verify beginner flow and explanatory markdown around the added `fm4ues.profiler` calls and structured JSON export ([`module1_timeseries_01_demand_forecasting.json`](../benchmarks/results/module1_timeseries_01_demand_forecasting.json)).
  - Review UES metric framing: Peak-5% MAE (`170.5 MW`), Ramp MAE (`126.7 MW/h`), 80% Winkler score (`1,147.7 MW`), and the perfect-weather-forecast upper-bound caveat.
  - Check the `fp32` vs. `bf16` vs. `fp16` precision sweep commentary — confirm Turing SM 7.5 `bf16` emulation (`329.7 J`) vs. `fp16` (`80.3 J`, `2.5×` lower GPU energy than `fp32`; `4.1×` lower than emulated `bf16`) is clear for readers on Ampere/Ada GPUs.
- [x] [`module1_timeseries/02_tsfm_benchmark_energy.ipynb`](../module1_timeseries/02_tsfm_benchmark_energy.ipynb) · *Status: New in Phase 2* · ([Module 1 README](../module1_timeseries/README.md) · [Website page](module1.html#benchmark))
  - Check transition from Notebook 01 and setup instructions for [`requirements-extras/tsfm.txt`](../requirements-extras/tsfm.txt).
  - Review contrast between smooth Swiss load (where univariate zero-shot FMs `Chronos-2`/`Chronos-Bolt`/`TiRex`/`TimesFM 2.5` beat `LightGBM`) and German solar PV (`DE_solar_generation_actual`, where weather+lag `LightGBM` `681.1 MW` and `Ridge` `781.6 MW` beat all univariate FMs `1,061.6–1,318.6 MW`).
  - Check raw negative-prediction diagnostics on solar PV, pretraining-cutoff leakage caveats, and stylized hourly imbalance-cost framing.
- [ ] [`module1_timeseries/02b_recent_holdout_solar.ipynb`](../module1_timeseries/02b_recent_holdout_solar.ipynb) · *Status: New 2026-11-28 (written by Claude, not yet author-reviewed)* · ([Module 1 README](../module1_timeseries/README.md#recent-hold-out-german-solar-pv-in-2026-02b_recent_holdout_solaripynb) · [Website section](module1.html#holdout))
  - Check the no-lookahead rule for archived weather forecasts (`previous_day1` for 00–06 UTC, `previous_day2` otherwise; asserted in the notebook) and the 12:00 UTC D-1 issue time.
  - Check the capacity proxy for Ridge/LightGBM (highest daily peak of the past 365 days): without it LightGBM is biased −17.9%; with it LightGBM 12.0% vs. Chronos-2 + forecast weather 11.2% nMAE.
  - Decide whether to extend the test window through winter (move `DATA_END`/`TEST_END`) before quoting the results more widely.

### Module 2 — Tabular Foundation Models
- [x] [`module2_tabular/01_tabular_intro.ipynb`](../module2_tabular/01_tabular_intro.ipynb) · *Status: Updated in Phase 1* · ([Module 2 README](../module2_tabular/README.md) · [Website page](module2.html))
  - Verify beginner pacing after adding `fm4ues.profiler`, Model Cards, and floor-area-weighted stock energy bias (`TabPFN v2` `-1.31%` vs. Random Forest `+4.07%`).
  - Check that calling `inspect_model` after `.fit()` and pinning `ModelVersion.V2` (`Prior-Labs/TabPFN-v2-reg`, Apache-2.0 w/ attribution) are well explained.
- [x] [`module2_tabular/02_tabular_fms_comparison.ipynb`](../module2_tabular/02_tabular_fms_comparison.ipynb) · *Status: New in Phase 2* · ([Module 2 README](../module2_tabular/README.md) · [Website page](module2.html#benchmark))
  - Review setup instructions for [`requirements-extras/tabular.txt`](../requirements-extras/tabular.txt) and split design (2022 random 5-fold CV, 2021 → 2022 temporal repeat vs. unseen buildings, and spatial `GroupKFold` by `community_area`).
  - Verify intuition for the GBDT vs. TabPFN split divergence (`LightGBM` `19.06` on repeat buildings; on unseen buildings `TabPFN v2` `27.92` vs. `LightGBM` `29.44`, n = 213) and `TabICLv2`'s `-5.94%` stock energy bias alongside its `80.4%` interval calibration.

### Module 3 — Multimodal, Geospatial EO & Local VLMs
- [x] [`module3_multimodal/01_encoder_decoder.ipynb`](../module3_multimodal/01_encoder_decoder.ipynb) · *Status: Updated in Phase 1* · ([Module 3 README](../module3_multimodal/README.md) · [Website page](module3.html))
  - Check intro narrative after adding `fm4ues.profiler`, EuroSAT UES-class F1 (*Residential*, *Industrial*, *Highway*), and the encoding-vs-decoding GPU energy comparison (`CLIP ~0.50 J/img` vs. `BLIP ~5.95 J/caption`).
- [x] [`module3_multimodal/02_geospatial_energy_fms.ipynb`](../module3_multimodal/02_geospatial_energy_fms.ipynb) · *Status: New in Phase 4* · ([Module 3 README](../module3_multimodal/README.md) · [Website page](module3.html#partD))
  - Review setup note for [`requirements-extras/multimodal.txt`](../requirements-extras/multimodal.txt) and Windows single-worker download note (`max_workers=1`) for `Cyrille37/solar-panels-IGN-bdortho`.
  - Check pedagogical clarity on `[0, 1]` Sentinel-2 RGB scaling for `SatlasPretrain Swin-V2-Base` (`97.1%` EuroSAT linear probe; `87.7%` 5-shot; `0.880` IGN PV F1), `SigLIP 2 Base` (`0.962` IGN PV AUC), and `RemoteCLIP` (`92.8%` probe vs. `32.9%` zero-shot).
  - Visually review sample selection and titles in `m3_rooftop_pv_examples.png` and `m3_geospatial_benchmark.png`.
- [x] [`module3_multimodal/03_vlm_and_multimodal_fusion.ipynb`](../module3_multimodal/03_vlm_and_multimodal_fusion.ipynb) · *Status: New in Phase 4* · ([Module 3 README](../module3_multimodal/README.md) · [Website page](module3.html#partE))
  - Review Part A VLM audit framing (`BLIP base` vs. `SmolVLM-500M-Instruct` vs. `Qwen2.5-VL-3B-Instruct`): highlight `SmolVLM`'s `90.0%` bare-roof PV false positives vs. `Qwen2.5-VL-3B`'s `100.0%` EPC OCR exact match (`192.8 J/roof` vs. `0.3–1.4 J/img` probes, probe energy measured on EuroSAT tiles → ~140–650× gap).
  - Verify clarity that the 12 EPC / utility bill cards are synthetic templates testing strict JSON extraction rather than real utility PII.
  - Review Part B Chicago aerial–tabular 5-fold CV fusion (`PCA-16`, zoom-19 Esri imagery): check explanation of why `Ridge` gains modest lift (`R² 0.051 -> 0.094`) while `TabPFN v2` gains zero lift (`0.182` tabular vs. `0.173`/`0.182` fused).

### Module 4 — Physics-Aware Power Grid Foundation Models
- [x] [`module4_grid/01_gridfm_genco.ipynb`](../module4_grid/01_gridfm_genco.ipynb) · *Status: New in Phase 3* · ([Module 4 README](../module4_grid/README.md) · [Website page](module4.html))
  - Check installation flow for [`requirements-extras/gridfm.txt`](../requirements-extras/gridfm.txt) (Module 4 downloads sequentially via `hf_hub_download`; the Windows `max_workers=1` note applies to Module 3 only).
  - Review contingency-ensemble explanation ($N-1$ PF vs. $N-k$ OPF up to $N-5$ / $N-10$) and AC ground-truth unit verification (`|ΔP|` sanity check).
  - Verify the core message ("fast ≠ certified feasible"): `batch=32` is `54×` faster than classical 118-bus AC-OPF counting the forward pass only and `11×` end-to-end (re-run 2026-11-30; was `47.6×`), with `0.00%` `Vm`/`Pg` violations via `bound_with_sigmoid` (the `0.00%` angle result is empirical — angles are not sigmoid-bounded), while soft bounds leave `0.84%` thermal violations and up to `204.9 MW` max nodal `|ΔP|` on 118-bus OPF.

---

## 2. Shared Package, Scripts & Dependencies

- [x] [`fm4ues/profiler.py`](../fm4ues/profiler.py) & [`fm4ues/metrics.py`](../fm4ues/metrics.py): review ModelCard schema, Option C telemetry assumptions (50 ms NVML polling + CodeCarbon country override `"CHE"`), and CO₂e factors (CH `30`, EU `230`, US `380 gCO₂/kWh`).
- [x] [`requirements.txt`](../requirements.txt) & `requirements-extras/`: review version pins in [`tsfm.txt`](../requirements-extras/tsfm.txt), [`tabular.txt`](../requirements-extras/tabular.txt), [`gridfm.txt`](../requirements-extras/gridfm.txt), and [`multimodal.txt`](../requirements-extras/multimodal.txt).
- [x] [`scripts/run_notebooks.py`](../scripts/run_notebooks.py) & [`scripts/build_benchmark_summary.py`](../scripts/build_benchmark_summary.py): verify CLI flags, JSON schema assumptions, and HTML/CSV regeneration flow.
- [x] [`CHANGELOG.md`](../CHANGELOG.md) & [`VERSION`](../VERSION): verify `v0.1.0` / `v0.2.0` release notes and future bump workflow match your repository conventions.

---

## 3. Website Pages & Figures (`docs/`)

- [x] Check all rendered pages on `https://bartonchentw.github.io/FM4UES-playground/` (light & dark mode, header `.version-badge`, mobile wrapping):
  - [`index.html`](index.html)
  - [`module1.html`](module1.html)
  - [`module2.html`](module2.html)
  - [`module3.html`](module3.html)
  - [`module4.html`](module4.html)
  - [`playbook.html`](playbook.html)
  - [`benchmarks.html`](benchmarks.html) (auto-generated by `scripts/build_benchmark_summary.py`)
- [x] Review key Phase 2–4 figures visually:
  - [`m1_benchmark_pareto.png`](assets/img/m1_benchmark_pareto.png)
  - [`m2_benchmark_splits.png`](assets/img/m2_benchmark_splits.png)
  - [`m3_geospatial_benchmark.png`](assets/img/m3_geospatial_benchmark.png) & [`m3_rooftop_pv_examples.png`](assets/img/m3_rooftop_pv_examples.png)
  - [`m3_vlm_audit.png`](assets/img/m3_vlm_audit.png) & [`m3_multimodal_fusion.png`](assets/img/m3_multimodal_fusion.png)
  - [`m4_grid_topology.png`](assets/img/m4_grid_topology.png) & [`m4_genco_results.png`](assets/img/m4_genco_results.png)
  - [`benchmarks_pareto.png`](assets/img/benchmarks_pareto.png)
- [x] Decide whether module download buttons (`module3.html`, `module4.html`) should keep pointing to `blob/module1-local-gpu/...` or switch to `blob/main/...` (both point to identical commits at `v0.2.0`). → Switched to `blob/main/...` (2026-11-28).

---

## 4. Workflow After You Edit Any Notebook

```bash
# 1. Re-execute an edited notebook top-to-bottom in the fm4ues kernel
python scripts/run_notebooks.py --notebook module2_tabular/01_tabular_intro.ipynb

# 2. Rebuild Benchmarks Hub CSVs, Pareto plot, and docs/benchmarks.html
python scripts/build_benchmark_summary.py

# 3. Verify imports, JSON schemas, and clean committed outputs across all 8 notebooks
python scripts/run_notebooks.py --smoke
python scripts/run_notebooks.py --audit-only
```

Once every review item above is checked off, bump [`VERSION`](../VERSION) (e.g., `0.3.0`), update [`CHANGELOG.md`](../CHANGELOG.md) and HTML header badges, push to `main`, and tag the new release.

---

## 5. Open items from the 2026-11-28 review

Everything that could be fixed in text was fixed. The items below change **code or results**, so they need a notebook re-run (then the workflow in Section 4), or they need an author decision. None is a blocker for publishing the corrected text; the first group should be settled before `v0.3.0`.

### Should fix before `v0.3.0`
- [x] **Module 4 · Pg check ignores out-of-service generators.** In the 118-bus OPF test set, 124 out-of-service generators (103 of 404 scenarios) keep `max_p_mw > 0`, so a predicted dispatch on them passes the `Pg` bound check. This may explain the `204.9 MW` max `|ΔP|`. Add an `in_service` mask and log the scenario/bus behind `dp_max_mw`. → **Done 2026-11-30, not a bug:** the `gridfm` transforms (`RemoveInactiveGenerators`/`RemoveInactiveBranches`) already drop out-of-service units and outaged branches before inference, so the checks never saw them; now asserted in `build_test_graphs`. The *reactive* limits did include switched-off units (training contract); the `Qg` check now uses in-service units only (violation rate unchanged). The `204.9 MW` is on the slack bus (scenario 1427, bus index 68) and comes from angle errors, not dispatch; a new diagnostic cell shows it is systematic (slack bus = 0.85% of nodes, 38% of nodes above 10 MW).
- [x] **Module 4 · Speedup fairness.** Classical times come from dataset metadata (Julia PowerModels + Ipopt, unknown hardware); GENCO timing excludes graph building/normalisation, and `batch=32` includes collation while `batch=1` does not. Time GENCO end-to-end (now caveated in the text). → **Done 2026-11-30:** both regimes are timed the same way, forward only and end-to-end from the raw tables. 118-bus AC-OPF: `54×` forward only, `11×` end-to-end; 30-bus: `12×` / `2.6×`. Classical times still come from dataset metadata (caveated).
- [ ] **Module 1 · "Day-ahead" framing.** Forecasts are issued at 00:00 for the same day (0–23 h ahead); a market day-ahead forecast is issued ~12:00 the day before (12–36 h). Reword everywhere or move the forecast origin. *(Solar: addressed by the new `02b_recent_holdout_solar.ipynb`, which issues at 12:00 UTC D-1 with archived weather forecasts; Notebooks 01/02 and Swiss load still use 00:00. An ENTSO-E API key would allow the same test for Swiss load.)*
- [ ] **Module 2 · Add a persistence baseline.** "Last year's EUI" gives ~11.1 kBtu/ft² MAE on the 2,239 repeat buildings, better than every model (`LightGBM` 19.06). Adding it makes the memorisation lesson concrete.
- [ ] **Licences & attributions (author decision).** Module 3 README/site list only Notebook 01 sources; add IGN BD ORTHO (MIT), Chicago Energy Benchmarking, Esri World Imagery (check its terms of use for tile downloads), SigLIP 2, RemoteCLIP (unspecified), Satlas, SmolVLM and Qwen2.5-VL-3B (**Qwen Research, non-commercial** — corrected 2026-11-28 in code, output, JSON and site).
- [ ] **CO₂ factor for Switzerland (author decision).** `30 g/kWh` is close to the domestic production mix; the consumption mix including imports is higher. Confirm the source you want to cite and label it in [`fm4ues/profiler.py`](../fm4ues/profiler.py) and the playbook.

### Methodology improvements (medium)
- [ ] **Module 3 · VLM JSON scoring.** One invalid number (`7,746`) makes SmolVLM's whole card score 0/5, and the prompt's `"A-G"` placeholder gets copied. "Miss/Halluc %" mixes formatting failures with hallucinations; consider lenient parsing and a placeholder-free prompt.
- [ ] **Module 3 · Probe regularisation.** Satlas embeddings are not L2-normalised while CLIP/SigLIP 2/RemoteCLIP are, yet all use `LogisticRegression(C=1)`.
- [ ] **Module 3 · Unverifiable number.** "94.0% vs 75.2% with ImageNet normalisation" (README, `module3.html`) has no committed output — add a cell or drop it.
- [ ] **Module 1 · Solar stress slice.** "Top-20 ramp days" are the sunniest days (ramp ∝ peak, r ≈ 1.0); use a variability measure (clear-sky index, day-to-day change). Label fixed, metric not. *(Notebook 02b adds a more useful slice: the 20 days with the largest weather-forecast error.)*
- [ ] **Modules 1–2 · CPU energy invisible.** Pareto charts plot GPU inference Joules only, so trained CPU baselines (e.g. ~108 s of LightGBM/Ridge training) look free.
- [ ] **Module 2 · Timing and bias.** `sec_tbl` (fit time) is computed but never shown or recorded; TabICLv2's −5.94% stock bias (−6.31% spatial) is unexplained.
- [x] **Module 4 · JSON-only numbers.** Max `|ΔP|` (204.9 MW), the signed cost gap and `gt_max_dp_mw` are quoted in the docs but not printed in the notebook. → Done 2026-11-30: new Table 2b.
- [ ] **`fm4ues` profiler.** Hardware tiers jump from "GPU <= 8 GB" to "GPU 16-24 GB" (Qwen at 7.72 GB peak is labelled 16–24 GB) — add ≤12/≤16 GB tiers. Consider `nvmlDeviceGetTotalEnergyConsumption` deltas (Volta+) instead of integrating `nvmlDeviceGetPowerUsage`, and note single-run energy noise (~8% between identical Chronos-Bolt runs).

### Cosmetic / minor code (fix at the next re-run)
- [ ] Figures: overlapping Chronos-2/TiRex labels (`m1_benchmark_pareto.png`); legends covering bars (`m2_benchmark_splits.png`; `m4_genco_results.png` panel A fixed 2026-11-30) and the "tuned GBDTs" title; impossible axis ranges (negative mJ, AUC > 1) in `m3_geospatial_benchmark.png` panel C; "Bare roof" label on forest/field PV-negative tiles (`m3_rooftop_pv_examples.png`, also the "bare-roof FP" metric name); truncated property types (`m3_multimodal_fusion.png`); "1 arrays" (`m3_vlm_audit.png`); ~~"k EUR/h" should be generic $/h (`m4_genco_results.png` panel C)~~ fixed 2026-11-30.
- [ ] Module 2 code: normalise `community_area` spelling variants (`LAKEVIEW`, `O'HARE`); use `== "Submitted Data"` instead of `str.contains("Submitted")`; LightGBM `subsample` needs `subsample_freq > 0`; pass `allow_writing_files=False` to CatBoost.
- [x] Module 4 code: mask outaged branches in thermal/angle checks; avoid `list_repo_files` so cached runs work offline; consider pinning `torchaudio`. → Done 2026-11-30: outaged branches were already removed by the transforms (now asserted); `repo_files()` falls back to the local HF cache (tested with `HF_HUB_OFFLINE=1`); `torchaudio==2.11.1` pinned in `gridfm.txt`.
- [ ] Module 3: `module3.html` shows two slightly different CLIP results (Notebook 01: 46.2/87.6%, Notebook 02: 46.3/87.5%); Notebook 02 has no pointer to Notebook 03.
- [ ] Module 1: Open-Meteo archive is reanalysis (ERA5-based), not station measurements; imbalance cost is scored on the median although the 80/40 EUR prices make q ≈ 0.67 cost-optimal (good teaching point); confirm the model release dates now cited in the notebooks (Chronos-Bolt Nov 2024, TiRex May 2025, TimesFM 2.5 Sep 2025, Chronos-2 Oct 2025).
