# Reliability-aware source-term inversion under degraded atmospheric radiation monitoring

Reproducibility package for the manuscript *"Reliability-aware source-term inversion for nuclear accidents under degraded atmospheric radiation monitoring"*
(submitted to *Journal of Environmental Radioactivity*).

The [revision package](revision/README.md) documents the **S3 seven-member ensemble**, predictive intervals, risk screening and the **availability-mask residual adapter**. Download the corresponding archives from [V1.1.0](https://github.com/jr030508/cla-reliability-aware-inversion/releases/tag/V1.1.0). The source tables in §3.4–3.5 use the seven-member run. The three-member comparisons in the original audit are historical controls.

The three scenarios use the same Copenhagen meteorological observations and settings, with different horizontal grids. The [grid specification](docs/meteorology_inputs.md) distinguishes replay of archived simulations from generating new fields.

The original scripts, three compressed simulated datasets and [V1.0.0 base checkpoints](https://github.com/jr030508/cla-reliability-aware-inversion/releases/tag/V1.0.0) remain available.

---

## Repository map

```
.
├── code/                     Model and experiment code
│   ├── models.py             CLA / CNN-LSTM / LSTM-Attention / 2D-CNN-Attention definitions
│   ├── data_pipeline.py      Dataset construction, splitting, transforms
│   ├── metrics.py            Error, coverage and interval-width metrics
│   ├── run_experiments.py    Capacity, robustness, generalization and ablation runs
│   ├── ensemble_uncertainty.py   Deep-ensemble split-conformal intervals
│   ├── robustness.py         Noise / station-loss / truncation / bias / LOD protocols
│   ├── tune_optuna.py        Historical TPE hyper-parameter search (candidates only)
│   ├── validate_dispersion.py    CALPUFF forward-model sanity checks
│   ├── aggregate_*.py        Result aggregation across seeds
│   └── ...
├── analysis/                 Audit, re-computation and figure-generation scripts
│   ├── audit_receptor_geometry.py          Receptor order locality + INP/CSV mapping
│   ├── audit_source_receptor_geometry.py   Source–receptor geometry heterogeneity
│   ├── recompute_predicted_group_coverage.py  Truth- vs prediction-grouped conformal coverage
│   ├── run_structured_station_outage.py    Radial-band and azimuth-sector structured outages
│   ├── replot_structured_outage.py         Structured-outage figure
│   ├── plot_reliability_workflow.py        Reliability workflow overview figure
│   ├── fit_validate_gate.py / apply_gate.py    Hybrid gate fitting and application
│   ├── run_patch_conformal_ood.py          Conditional (Mondrian) conformal patch experiments
│   └── analyze_tadrg_outputs.py            Gate discrimination and calibration audits
├── data/
│   ├── calpuff_inputs/       CALPUFF and CALMET inputs for the 1978-10-19 Copenhagen (GBHG) case
│   │                         (CALPUFF-s1/s2/s3.INP, CALMET_shared.INP, CALMET01_shared.DAT,
│   │                          CALMET_shared.LST, surf.dat, up2.dat, geo.dat, lu.dat,
│   │                          ctgproc.inp, GBHG_terrain.tif) — see docs/meteorology_inputs.md
│   ├── simulated/            Full CALPUFF simulated datasets, gzip-compressed
│   │                         (data_s1/s2/s3.csv.gz, ~20 MB each; decompress with `gzip -d`)
│   ├── checkpoint_manifest.csv  Per-file checksums and provenance of all 36 checkpoints
│   ├── figure_source/        One CSV per manuscript figure
│   └── audits/               Configuration, geometry, gate and coverage audits
├── figures/                  Rendered audit figures (PDF / PNG / SVG)
│   ├── Fig_gate_audit.*              Reliability-gate audit, panels a-d
│   └── Fig_coverage_observability.*  Truth- vs prediction-grouped coverage
├── docs/
│   └── figure_source_map.md  Figure → source CSV → script correspondence
├── config.json               Experiment configuration
├── frozen_hyperparameters_manuscript.json   Frozen hyper-parameters used for all reported runs
└── requirements.txt
```

---

## Reproducing the initial submission (V1.0.0)

The historical task-decomposition script pools seed-level predictions. For the revised paired comparison the unit is one test configuration after componentwise median aggregation (4,000 pairs per task).

| Result in the manuscript | Source file | Generating script |
|---|---|---|
| Conformal calibration, marginal coverage | `data/figure_source/Fig01_conformal_calibration_source.csv` | `code/ensemble_uncertainty.py` |
| Worst-subgroup coverage (global vs Mondrian) | `data/figure_source/Fig02a_worst_subgroup_coverage_source.csv` | `code/ensemble_uncertainty.py` |
| Risk-stratified Mondrian intervals | `data/figure_source/Fig02b_risk_mondrian_source.csv` | `analysis/run_patch_conformal_ood.py` |
| Station-deactivation scaling | `data/figure_source/Fig03_station_deactivation_source.csv` | `code/robustness.py` |
| Hybrid gate acceptance / rejection | `data/figure_source/Fig04_reliability_gate_source.csv` | `analysis/fit_validate_gate.py` |
| Per-condition residual failure rate + Wilson bound | `data/audits/condition_audit.csv` | `analysis/analyze_tadrg_outputs.py` |
| Gate discrimination (AUROC / AUPRC) by scope | `data/audits/discrimination_scope_audit.csv` | `analysis/analyze_tadrg_outputs.py` |
| Gate threshold feasibility | `data/audits/gate_calibration_audit.csv` | `analysis/analyze_tadrg_outputs.py` |
| Risk-indicator redundancy | `data/audits/feature_redundancy_audit.csv` | `analysis/analyze_tadrg_outputs.py` |
| **Truth- vs prediction-grouped subgroup coverage** | `data/audits/predicted_group_coverage_audit.csv` | `analysis/recompute_predicted_group_coverage.py` |
| Inference latency | `data/audits/runtime_summary.csv` | `code/run_experiments.py` |
| Structured (radial / azimuth) station outage | `data/figure_source/structured_outage_summary.csv`, `Fig_structured_outage_performance_JER_source.csv` | `analysis/run_structured_station_outage.py` |
| Mask sizes (46/45/45 radial; 34 per sector) | `data/figure_source/structured_outage_mask_manifest.csv` | `analysis/run_structured_station_outage.py` |
| Task-dependent negative transfer | `data/figure_source/Fig06_task_decomposition_source.csv` | `code/aggregate_results.py` |
| CALPUFF configuration (MCHEM/MWET/MDRY = 0, Z0IN = 0.25 m, NSECDT = 1200 s) | `data/audits/calpuff_configuration_audit.csv` | `analysis/audit_receptor_geometry.py` |
| Receptor coordinates and order locality | `data/audits/receptor_coordinates_exact.csv`, `station_order_locality_summary.csv`, `station_order_permutation_distribution.csv` | `analysis/audit_receptor_geometry.py` |
| Source–receptor geometry heterogeneity | `data/audits/source_receptor_geometry_audit.csv` | `analysis/audit_source_receptor_geometry.py` |

### Re-running the audit scripts

The three audit scripts added for the revision are pure re-computations: they read already-archived
prediction tables and re-group samples. They do **not** retrain models or re-run CALPUFF.

```bash
python analysis/recompute_predicted_group_coverage.py   # -> data/audits/predicted_group_coverage_audit.csv
python analysis/audit_source_receptor_geometry.py       # -> data/audits/source_receptor_geometry_audit.csv
```

Both scripts resolve paths relative to their own location; adjust the `BASE`/`SRC` constants if you
relocate the prediction tables.

---

## Initial audit results (historical three-member analysis)

**1. Conditional-coverage subgroups are recoverable from model outputs.**
Holding the numerical group boundaries fixed and assigning the same 4 000 test samples by *predicted*
instead of *true* values reproduces the subgroup coverage to within 1.3 percentage points
(90 % global split-conformal, Scenario 3, CLA):

| Subgroup | Grouped by truth | Grouped by prediction | Difference |
|---|---|---|---|
| Release intensity, upper tercile | 79.40 % | 79.04 % | −0.36 pp |
| Release height 1–40 m | 70.36 % | 71.62 % | +1.25 pp |
| Spatial boundary (X) | 84.87 % | 84.73 % | −0.14 pp |
| Spatial boundary (Y) | 84.87 % | 84.65 % | −0.22 pp |

**2. The learned gate detects station and temporal degradation, not failure in general.**
Failure-detection AUROC is 0.949 / 0.940 / 0.869 (release rate / horizontal location / release height)
over the union of all conditions, and falls to 0.747 / 0.749 / 0.834 once extreme conditions are excluded.
Horizontal location admits no threshold satisfying the 10 % tolerance on the calibration set
(best available Wilson upper bound 10.53 %), so that output is handled by the protocol gate only.

**3. Source–receptor geometry is heterogeneous across scenarios.**
Scenario 1 has a fixed source with receptors at 1.77–6.20 km (median 3.66 km) spanning bearings
38.2°–152.9°. Scenarios 2–3 resample the source inside a 5 km × 5 km box
(UTM X 340.08–345.08 km, Y 6177.11–6182.11 km); the nearest-receptor distance varies from
0.004 km to 4.07 km (median 1.42 km).

The two audit figures above are rendered in `figures/` (`Fig_gate_audit` and
`Fig_coverage_observability`, PDF / PNG / SVG at 300 dpi) and can be regenerated with
`python analysis/plot_gate_and_coverage_audit.py`.

---

## Data availability

| Item | Location |
|---|---|
| Code, figure source data, audits, receptor coordinates | this repository |
| CALPUFF input files for the three scenarios (`data/calpuff_inputs/CALPUFF-s1/s2/s3.INP`) | this repository |
| CALMET control file, the S1 field for the common 1978-10-19 event (`CALMET_shared.INP`, `CALMET01_shared.DAT`, `CALMET_shared.LST`), plus `surf.dat`, `up2.dat`, `geo.dat`, `lu.dat`, `ctgproc.inp`, `GBHG_terrain.tif` | this repository |
| Full CALPUFF simulated datasets, ~900 MB uncompressed (`data/simulated/data_s1/s2/s3.csv.gz`, ~20 MB each) | this repository, gzip-compressed |
| Trained model checkpoints, 36 in total (`best_model.h5`, 4 models × 3 seeds × 3 scenarios, ~1.0 GB) | this repository, **Releases** (see [Trained model checkpoints](#trained-model-checkpoints)) |
| S2 / S3 grids | 25 × 25 cells at 0.5 km. See [domain preparation](docs/meteorology_inputs.md) for the input template and required geophysical data. |
| S3 revision | [V1.1.0](https://github.com/jr030508/cla-reliability-aware-inversion/releases/tag/V1.1.0) and [verification instructions](revision/README.md) |

### Trained model checkpoints

The 36 original base checkpoints are bundled per scenario and attached
to the repository **Releases** (single-file limit 2 GB there, versus the 100 MB per-file limit
inside a git repository):

| Release asset | Contents | Size | MD5 |
|---|---|---|---|
| `scenario_1_weights.tar` | 4 models × 3 seeds, Scenario 1 | 259.9 MB | `df960e9e8952c600c51b508437b1df7f` |
| `scenario_2_weights.tar` | 4 models × 3 seeds, Scenario 2 | 259.9 MB | `e003747e6e78476c85fad0505d24dca0` |
| `scenario_3_weights.tar` | 4 models × 3 seeds, Scenario 3 | 267.8 MB | `b136fe77a7dc452a3be3699383308bdd` |

All 36 checkpoints come from the runs whose outputs reproduce the reported numbers exactly:
Scenario 1 `0.02029`, Scenario 2 `0.05652 km / 0.05371`, Scenario 3 `0.0583 / 0.12701 km / 0.0760`
(verified with `verify_checkpoint_provenance.py`).

```bash
# download from the Releases page, then
tar -xf scenario_1_weights.tar   # -> scenario_1/iid/order_original/<MODEL>/seed_<SEED>/best_model.h5
```

Only `best_model.h5` (the checkpoint with the lowest validation loss, `save_best_only=True`)
is archived; per-file checksums and their provenance are listed in `data/checkpoint_manifest.csv`.

### What is deliberately not archived

The exploratory runs under `outputs/` (~2.7 GB: architecture ablations, capacity scaling,
hyper-parameter sensitivity and smoke tests) are **not** archived. No number reported in the
manuscript comes from those runs — they only motivated the frozen configuration now recorded in
`frozen_hyperparameters_manuscript.json`. Their aggregated summaries are already included in
`data/audits/` and `data/figure_source/` where they are cited.

### Decompressing the simulated datasets

The three full simulation datasets are stored gzip-compressed to keep the repository lightweight
(~60 MB total vs ~900 MB uncompressed). Restore the original filenames expected by
`code/data_pipeline.py` with:

```bash
cd data/simulated
gzip -dk data_s1.csv.gz   # -> data s1.csv
gzip -dk data_s2.csv.gz   # -> data s2.csv
gzip -dk data_s3.csv.gz   # -> data s3.csv
```

(gzip -d decompresses; add -k to keep the .gz files. On Windows, 7-Zip or `gzip` from Git Bash both work.)
Checksums (MD5) are provided in `data/simulated/md5sums.txt` for integrity verification.

## Meteorological case

All scenarios use the Copenhagen event on 19 October 1978, including the study window 12:00–16:00, at 0.5 km grid spacing. S1 uses 20 × 20 cells. S2 and S3 use 25 × 25 cells. Read [the domain settings and replay instructions](docs/meteorology_inputs.md) before working with the control files.

---

## Environment

```
python >= 3.9
numpy>=1.24,<3   pandas>=2.0,<3   scipy>=1.10,<2   tensorflow>=2.15,<2.19
```

Install with `pip install -r requirements.txt`. Figure scripts additionally use
`matplotlib` and `seaborn`.

---

## Hyper-parameters

All reported results come from a **frozen** hyper-parameter set
(`frozen_hyperparameters_manuscript.json`), revalidated from scratch with identical data splits,
epoch budget, early-stopping rule and three training seeds. `tune_optuna.py` is retained only to
document how the candidate configurations were generated; its search-time validation loss is not
used as evidence anywhere in the paper.

---

## License

Code: MIT (see `LICENSE`).
Data and figure source tables: CC BY 4.0 (see `DATA_LICENSE.md`).

## Citation

*To be completed once the manuscript reference is available.*
