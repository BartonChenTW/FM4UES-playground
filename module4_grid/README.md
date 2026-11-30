# Module 4: Grid Foundation Models (`GridFM / GENCO`)

**Goal:** Move from tabular and time-series data to **physical network graphs**, evaluating **GENCO Base** (`GNS_heterogeneous`, Apache-2.0) on held-out AC Power Flow (PF) and AC Optimal Power Flow (AC-OPF) contingency test sets for **IEEE 30-bus** and **IEEE 118-bus** grids, and testing whether neural speed translates into certified physical feasibility.

## Notebook

1. **[`01_gridfm_genco.ipynb`](01_gridfm_genco.ipynb)** — requires `pip install -r requirements-extras/gridfm.txt`:
   - Evaluates 4 official **GENCO Base** checkpoints (`20.07 M` parameters, 12 heterogeneous GNN layers, 8 attention heads, hidden dim 48) on held-out `splits["test"]` scenarios (partitions `0..14`, `0` train/val overlap).
   - Contrasts **AC Power Flow** vs. **AC-OPF**, **DC linear approximations** (`Va_dc`, `p_mw_dc`), and **classical solver wall times** (`runtime_data.parquet`).
   - Measures electrical accuracy, economic optimality gap, nodal AC power-balance residuals (`|ΔP|`, `|ΔQ|`) and where the worst ones occur, operational limit violation rates (in-service equipment only), `batch=1` vs. `batch=32` speed timed both forward-only and end-to-end (including graph construction), and NVML + CodeCarbon energy consumption.

## Data and models

| Item | Source | Licence |
| :--- | :--- | :--- |
| GENCO Base checkpoints (`PF` & `OPF`, ~80.4–80.5 MB each) | [`gridfm/genco-pf-datakit`](https://huggingface.co/gridfm/genco-pf-datakit), [`gridfm/genco-opf-datakit`](https://huggingface.co/gridfm/genco-opf-datakit) | Apache-2.0 |
| Held-out test scenarios (`pf_small_case30_ieee`, `opf_small_case30_ieee`, `pf_small_case118_ieee`, `opf_small_case118_ieee`) | [`gridfm` HF Datasets](https://huggingface.co/gridfm/datasets) | Apache-2.0 |

All test splits in `gridfm-datakit` are **contingency ensembles** rather than intact-only benchmarks: the PF splits (`404` scenarios each) consist 100% of single contingencies ($N-1$: generator or branch outage), while OPF tests multi-outage $N-k$ regimes up to $N-5$ on 30-bus (`355` scenarios) and $N-10$ on 118-bus (`404` scenarios).

## Results (held-out `splits["test"]` scenarios from partitions `0..14`)

### 1. Accuracy, economic dispatch & physics residuals

| Task · Grid | N test | Vm MAE (pu) | Va MAE (deg) | DC Va MAE (deg) | Mean \|ΔP\| (MW) | P95 \|ΔP\| (MW) | Max \|ΔP\| (MW) | OPF \|ΔC\| (%) | DC \|ΔC\| (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PF · IEEE 30-bus** | 404 | 0.0001 | 0.022° | 1.621° | 0.0040 | 0.0132 | 0.050 | – | – |
| **OPF · IEEE 30-bus** | 355 | 0.0018 | 0.028° | 1.771° | 0.0061 | 0.0205 | 0.368 | **0.144%** | 8.141% |
| **PF · IEEE 118-bus** | 404 | 0.0001 | 0.285° | 1.831° | 0.0883 | 0.2818 | 2.016 | – | – |
| **OPF · IEEE 118-bus** | 404 | 0.0110 | 1.497° | 3.095° | 1.4738 | 4.6529 | **204.899** | **1.537%** | 4.812% |

- **Constraint feasibility on OPF (where bounds are active):** All checks cover in-service equipment only: the `gridfm` transforms remove out-of-service generators and outaged branches before inference (asserted in the notebook), and the `Qg` limits are summed over in-service units. GENCO enforces `Vm` and `Pg` limits via `bound_with_sigmoid`, yielding **0.00%** `Vm` and **0.00%** active-generation `Pg` violation rates by construction on both 30-bus and 118-bus OPF; branch-angle limits (±30°) are not architecturally bounded but also show **0.00%** violations. Soft constraints remain nonzero: `Qg` violation rate is **0.20%** (30-bus) / **0.07%** (118-bus), and branch thermal limit (`rate_a`) exceedance is **0.55%** (`0.001 MVA` mean) on 30-bus and **0.84%** (`0.039 MVA` mean) on 118-bus (vs. **0.00%** on AC-OPF ground truth).
- **The worst mismatch sits on the slack bus (118-bus OPF):** the `204.9 MW` maximum is at the slack bus (bus index 68, IEEE bus 69) in scenario 1427, a two-line outage, where GENCO's slack generation is close to the truth (`736` vs `747 MW`); the mismatch comes from the predicted voltage angles (`3.99°` mean angle error in that scenario vs `1.50°` overall). The slack bus is `0.85%` of nodes but `38%` of the nodes with `|ΔP| > 10 MW` (mean `19.6 MW` vs `1.1–1.6 MW` elsewhere), and 45 of 404 scenarios have a node above `50 MW`.
- **Contingency depth impact (118-bus OPF):** Mean `|ΔP|` rises from `1.084 MW` (line-intact scenarios) and `1.205 MW` ($N-1$) to `1.487 MW` (line outages) and `1.519 MW` ($N-2..10$), with economic gap moving from `1.208%` ($N-1$) to `1.593%` ($N-k$).

### 2. Solve latency, speedup & energy footprint

GENCO is timed two ways: **forward only** (pre-built graphs → GPU → forward pass → host) and **end-to-end (E2E)** (raw scenario tables → graph construction, normalisation and masking → collation → GPU → forward pass → host).

| Benchmark | Classical AC (ms) | Classical DC (ms) | Fwd b=1 (ms) | Fwd b=32 (ms) | E2E b=1 (ms) | E2E b=32 (ms) | Speedup vs AC (fwd b=32) | Speedup vs AC (E2E b=32) | Peak VRAM (GB) | mJ / solve (fwd / E2E b=32) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PF · IEEE 30-bus** | 1.32 | 0.45 | 73.52 | 2.879 | 82.31 | 12.014 | 0.5x | 0.1x | 0.132 | 154 / 350 |
| **OPF · IEEE 30-bus** | 33.57 | 6.75 | 71.77 | 2.755 | 89.39 | 12.897 | **12.2x** | **2.6x** | 0.132 | 146 / 373 |
| **PF · IEEE 118-bus** | 4.26 | 1.40 | 70.67 | 3.046 | 99.16 | 15.027 | 1.4x | 0.3x | 0.288 | 335 / 792 |
| **OPF · IEEE 118-bus** | 161.76 | 42.44 | 70.87 | 2.996 | 102.21 | 14.460 | **54.0x** | **11.2x** | 0.287 | 329 / 740 |

- **Batching matters:** Single-shot GPU inference (`batch=1`, `71–74 ms` forward, `82–102 ms` end-to-end) is kernel-launch-bound and *slower* than CPU Newton-Raphson for small PF (`1.3–4.3 ms`). Batched screening (`batch=32`) brings the forward pass to `2.8–3.0 ms/solve`, still slower than Newton-Raphson on PF-30 (`0.5x`) and roughly on par on PF-118 (`1.4x`).
- **Count the whole pipeline:** on 118-bus AC-OPF (`161.76 ms` classical) GENCO is **`54x` faster counting the forward pass only, but `11x` end-to-end** (`14.5 ms/solve`), because building and normalising each graph (~10 ms per scenario, plain `pandas`/PyTorch, not optimised) costs several times the batched forward pass. On 30-bus AC-OPF the end-to-end gain is only `2.6x`.
- **Speedup caveat:** classical AC/DC times are the per-scenario solver runtimes stored in `runtime_data.parquet` (recorded by `gridfm-datakit` on the dataset authors' hardware, returning solutions feasible to solver tolerance), whereas GENCO times are measured on the GPU below and exclude the AC feasibility check still required afterwards. GPU timings vary by about 10% between identical runs; treat the speedups as indicative.
- **Fast ≠ certified feasible:** Because max nodal `|ΔP|` reaches `204.9 MW` and thermal/reactive bounds are soft, use GENCO for **rapid contingency screening or warm-starting AC-OPF solvers**, paired with a post-hoc feasibility verifier.

## Measured runtime & whole-notebook energy

Measured on NVIDIA Quadro RTX 6000 (`24 GB`, PyTorch `2.11.0+cu128`, `gridfm-graphkit==0.9.0.3`, cached parquets & checkpoints).

| Telemetry Scope | Duration (s) | GPU (Wh) | CPU + RAM (Wh, modeled) | Total (Wh) | CO₂ CH 30 g/kWh (mg) | CO₂ EU 230 g/kWh (mg) | CO₂ US 380 g/kWh (mg) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Profiled steps (GPU only, NVML 50 ms) | 140.7 | 1.3587 | – | 1.3587 | 40.76 | 312.50 | 516.30 |
| Whole notebook (CodeCarbon offline) | 179.0 | 1.3702 | 5.5297 | 6.9000 | 207.00 | 1,586.99 | 2,621.99 |

Structured results are exported to [`benchmarks/results/module4_grid_01_gridfm_genco.json`](../benchmarks/results/module4_grid_01_gridfm_genco.json) and figures to `docs/assets/img/m4_grid_topology.png` and `docs/assets/img/m4_genco_results.png`. See also the [Module 4 site page](https://bartonchentw.github.io/FM4UES-playground/module4.html).
