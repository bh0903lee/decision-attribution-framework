# Decision Attribution Framework (DAF): code and analysis outputs

This package contains the code, configurations, processed data and analysis outputs for the paper on upgrade misattribution
in measure-then-decide decision support and the Decision Attribution Framework (DAF), an audit system whose report generator
and rule table are in `daf/` (section Rule table and audit). It is a
value-checking archive: the values reported in the tables, figures and text of the paper and its Supplementary Material
are stored in the analysis outputs in `results/`, scripts in `scripts/` check selected reported values against them, and the package recomputes these outputs from the per-instance rows (see
Per-instance rows below) in minutes, the headline real-data contrasts and the synthetic-comparison values from the
included extracts in seconds, and the per-instance rows from the configurations (CPU-hours). The values of the grocery
source, which the paper reports with the other demand sources (Tables 5 to 7, S24, S48 and S49 and Figs. 2, 4, 5, S4 and S9, including the
audit-to-deployment comparison) and Part C and Table S35 of the Supplementary Material in detail, are stored as aggregates only: its data are downloaded by an included script and not redistributed, and its rows
regenerate from the raw file (see Grocery source); the same holds for the M5 stores and, for the raw data, the gas-sensor array
(M5 source, Gas-sensor array). Code that typesets tables or draws figures is not included. The paper
and the package name some things differently; the section Terms used in the paper and identifiers used in the package
maps one to the other.

Authors: Byounghwa Lee (Electronics and Telecommunications Research Institute) and Kyungwon Kim (Incheon National University,
corresponding author). Paper: "A decision attribution framework for identifying the sources of gains from model upgrades in
measure-then-decide decision support systems" (manuscript submitted to Knowledge-Based Systems). This is release v1.2;
table, figure and section numbers refer to the submitted manuscript and its Supplementary Material.

Release v1.2 adds the selection stability and margin sensitivity of the recommended system (`daf/selection_margin.py`,
`results/selection_margin.json` and `results/family_A/selection_margin.json`; Section 7.5 of the main text and Tables S46
and S47 of the Supplementary Material) and updates the table, figure and section numbers of this README and of the docstrings of
`daf/attribution_baselines.py`, `daf/audit_deploy.py` and `daf/audit_deploy_ext.py` to the final manuscript; no code
changed. Release v1.1 added to v1.0, whose files it left unchanged, the gas-sensor array with
the classifier settings tuned in time order (`gas/tune_run.py`, `gas/build_losses.py`, outputs in `results/gas_tuning/`;
Table 8 of the main text and Table S36), and the comparison with Shapley values and an ablation path
(`daf/attribution_baselines.py`, `results/attribution_baselines.json`; Table 9 and Section 9.3 of the main text). The
gas outputs of v1.0 (`results/gas.json`, `results/gas_draws.json`, `results/gas_rolling.json`) are those of the fixed
classifier settings, which the paper reports in Table S45 of the Supplementary Material.

## Requirements

- Linux or another POSIX system (the code uses `fcntl`, `resource` and `signal.setitimer`).
- Python 3.12 and the pinned packages: `python -m pip install -r requirements.lock`.
  `openpyxl` (pinned in the lock file) is needed only to rebuild the processed data from the raw files.
  `curl` and `sha256sum` are needed only by `scripts/fetch_grocery_data.sh` and `scripts/fetch_gas_data.sh`.
  The gas-sensor analysis (`gas/`) also needs scikit-learn 1.5.2 (`python -m pip install -r gas/requirements.txt`).
- CPU only, single-threaded BLAS. The entry points set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`
  to 1; set them yourself when importing the modules from your own code.
- Tested with Python 3.12.3, numpy 2.2.6 and scipy 1.15.3.
- Python versions of the reported runs: the main analyses Python 3.12.3; the computing-time benchmark of model family B
  (Supplementary Material, Section D.6) Python 3.12.16; that of model family A (Section D.10) Python 3.12.10. Each
  `runtime.json` records the version used.

## Layout

| Folder | Content |
|---|---|
| `src/acquisition_study/` | Finite-grid design module (`design.py`), real-data tasks (`real.py`), class-weight learning (`episodic.py`), runtime |
| `legacy/acquisition_study_synthetic/` | Design module used for the synthetic comparison (see Provenance (a)) |
| `configs/` | One configuration per experiment, plus `smoke.json` |
| `data/processed/` | Processed real-data instances (Online Retail II, Sales Transactions Weekly; `*_prelim_instances.json`: windows admitted by the pre-decision eligibility rule). The C-MAPSS instances and the grocery and M5 windows are not included; they are generated locally from the NASA files, the downloaded Hierarchical Sales Data file and the M5 competition files (`DATA_NOTICE.md`) |
| `scripts/` | Experiment runner, value checks, processed-data builders, download script of the grocery file, extract builders |
| `analysis/` | One analysis script per experiment, plus the descriptive scripts, the scripts of Part C of the Supplementary Material (grocery, distribution-free order, full record) and the computing-time benchmark (`runtime_benchmark.py`) |
| `daf/` | DAF report generator with the rule table (`daf_report.py`, `RULE_TABLE.md`), loader of the per-window losses (`rows_loader.py`), the reports of the demand audits, the readings across settings, audit to deployment and transfer, the readings of the second decision structure, the comparison with Shapley values and an ablation path (`attribution_baselines.py`), and the selection stability and margin sensitivity (`selection_margin.py`) |
| `gas/` | Gas-sensor array: parser of the downloaded file, model fitting with fixed settings (`run.py`) and with settings tuned in time order (`tune_run.py`, `build_losses.py`), audit and deployment |
| `results/` | Analysis outputs used by the paper (`results/family_A/`: model family A, section Two incumbent model families; `results/gas_tuning/`: gas-sensor array with tuned settings, section Gas-sensor array) |
| `cohort/` | Pre-decision cohort analysis (own code, configurations and tests) |
| `calendar_sensitivity/` | Retail calendar sensitivity analysis (own code, configuration and tests) |
| `tests/` | Tests of the core package |

## Quick checks

```
python scripts/validate.py                          # core tests (about 10 minutes; single-threaded BLAS)
python run.py --stage smoke --out /tmp/smoke         # small end-to-end run of the core package (without the C-MAPSS task)
python run.py --stage verify                         # SHA-256 check of the core files against source_manifest.json
python -m unittest discover -s tests -p test_daf_rules.py   # rule table of the DAF report on synthetic controls (seconds)
python daf/decision_structure_readings.py --out /tmp/order_cost_readings.json   # readings of Table S26 from results/order_cost.json
python scripts/verify_headline_rows.py               # headline real-data contrasts from the per-window extract (seconds)
python scripts/verify_reported_values.py             # synthetic-comparison values, Table S15 checks and cross-file consistency of results/ (seconds)
python scripts/verify_three_source_values.py         # Tables S20 to S22, S24, S27, S28, S32 and S35 and the statements on the grocery source and the distribution-free order against results/ (under a second)
python analysis/check_numerical_diagnostics.py      # outcome-grid diagnostics of the Supplementary Material (under a minute; --full: about 25 CPU-minutes; --workers N to parallelise)
(cd cohort && python -m unittest discover -s tests)
(cd cohort && PYTHONPATH=src python -m cohort_analysis --mode smoke --config configs/smoke.json --out /tmp/cohort_smoke)
(cd calendar_sensitivity && PYTHONPATH=src python -m unittest discover -s tests)
(cd calendar_sensitivity && CALENDAR_OUTPUT_ROOT=/tmp PYTHONPATH=src python -m calendar_sensitivity.cli benchmark --out /tmp/calendar_benchmark)
```

Output folders of the runners must not exist and must lie outside the package. The analysis and extract scripts write
the file named by `--out`; give them new paths. Most overwrite an existing file of that name, and
`analysis/cost_ratio_sensitivity.py` refuses to write if the file exists. The calendar commands write only below
`CALENDAR_OUTPUT_ROOT` (default: the system temporary folder) and need an absolute `--out`.

## Check the reported values

Each value reported in the paper is read from the result file named below. The scripts in the last column recompute that
file: the analysis scripts from the per-instance rows (commands in Recompute the analysis outputs below),
`verify_headline_rows.py` and `verify_reported_values.py` from the included extracts in seconds.
`verify_three_source_values.py` compares the printed values of Table S24 of the Supplementary Material, of Tables S32 and S35 and of Part C of the
Supplementary Material with the result files. Fig. 1 is a schematic. Figs. 3 and 4 of the main text and Figs. S4, S5 and S9 to S11 of the Supplementary Material show gift retail, weekly
sales, grocery, M5 store CA_1 (Figs. 4, S4 and S9) and the synthetic tasks (Fig. S11), Fig. 5 and Figs. S6 and S8 the M5 stores and the audit-to-deployment comparison (section Rule table and audit), and Figs. 2, 3, 5 and S9, Fig. S8 and Tables 5 to 7 and S41 show model families A and B side by side (section Two incumbent model families). Tables S48 and S49 of the Supplementary Material summarise values that the paper
reports in the sections and tables they cite. The values of Tables 2, 5 (grocery and M5 rows), 8, 6 and 7, of Fig. 2, of Tables S32 and S33 (grocery and M5), S34 and S35 (M5 column) and of Figs. 5 and S6 to S9 (M5 panels), of Table S41 and of Part D of
the Supplementary Material are in the files of the section Rule table and audit.

What is recomputed and what is only checked: the results of gift retail, weekly sales, the turbofan benchmark and the
synthetic tasks are recomputed from per-instance data (shipped extracts, or the per-instance rows). The results of the
grocery source (`grocery.json`, `grocery_dispersion.json` and the grocery entries of `quantile_information_curve.json` and
`full_record_orders.json`) are checked against the shipped aggregates only, because the grocery windows and rows cannot
be redistributed; a reader regenerates them with the four steps of the section Grocery source (download, build the
windows, run, analyse). The grocery source enters the paper (Tables 5 to 7, S24, S48 and S49 and Figs. 2, 4, 5, S4 and S9) and Part C of the Supplementary Material.

| Paper item | Values in (`results/`) | Recomputed by |
|---|---|---|
| Fig. S11, Table S17 | `transition_map.json` | `analysis/analyze_transition_map_and_public_data.py --synthetic-only` |
| Fig. S1, Tables S3 and S4, Fig. S2; gift retail entry of the last row of Table S35 | `public_data.json` | `analysis/analyze_transition_map_and_public_data.py`; H4 also `scripts/verify_headline_rows.py` |
| Table S5; gift retail rows of Table 5 and gift retail and turbofan columns of Table S32; Figs. 3a and 3b | `crossed_arms.json`, `component_analysis.json` | `analysis/analyze_crossed_arms.py`, `analysis/analyze_components.py`; contrasts also `scripts/verify_headline_rows.py`, interval levels `scripts/verify_reported_values.py`, printed values of Table S32 `scripts/verify_three_source_values.py` |
| Fig. S10, Table S6 | `crossed_arms.json`, `crossed_arms_factorial.json` | `analysis/analyze_crossed_arms.py`, `analysis/crossed_arms_factorial.py`; Table S6 summaries also `scripts/verify_headline_rows.py` |
| Table S8 | `component_analysis.json`, `crossed_arms.json` | `analysis/analyze_components.py`, `analysis/analyze_crossed_arms.py` |
| Table S7; weekly sales rows of Table 5 and column of Table S32; Table S35 and Fig. 4 | `component_analysis.json`, `dispersion_analysis.json`, `crossed_arms.json`, `public_data.json` | `analysis/analyze_components.py`, `analysis/analyze_dispersion.py`; A1, H9 and H16 to H19 also `scripts/verify_headline_rows.py`, interval levels `scripts/verify_reported_values.py`, printed values of Tables 5 and 8 `scripts/verify_three_source_values.py` |
| Table S9; Table S24 | `dispersion_analysis.json`, `estimated_dispersion.json` | `analysis/analyze_dispersion.py`, `analysis/analyze_estimated_dispersion.py`; H20 and H21 also `scripts/verify_headline_rows.py`, rows shared by the two files `scripts/verify_reported_values.py`, printed values of Table S24 `scripts/verify_three_source_values.py` |
| Table S10 | `dispersion_analysis.json` | `analysis/analyze_dispersion.py` |
| Table S12 | `estimated_dispersion.json` | `analysis/analyze_estimated_dispersion.py` |
| Table S13, Table S14 | `pre_decision_cohort_real.json`, `pre_decision_cohort_synthetic.json` | cohort analysis (`cohort/`, see Re-run the experiments) |
| Table S16 | `synthetic_comparison_summary.json` | `scripts/verify_reported_values.py` (from `synthetic_comparison_test_regrets.jsonl.gz`) |
| Tables S18 and S19, Fig. S3 | `class_weight_learning.json` | `analysis/analyze_class_weight_learning.py` |
| Table S11 | `target_quantile.json` | `analysis/analyze_target_quantile.py` |
| Table S15 | `prelim_crossed.json` | `analysis/analyze_prelim_crossed.py`; reading rules, identities, scale bases, counts and the values quoted in the text also `scripts/verify_reported_values.py` |
| Table S48 (grocery row of the sample selection) and the grocery paragraph of Section B.6 (every grocery window admitted by the pre-decision eligibility rule; descriptive) | `grocery_prelim_crossed.json` | stored aggregate: crossed comparison of the grocery windows built from the downloaded file by the eligibility rule of Table S15 (1,794 windows, 72 not in the main analysis), the models and systems of the crossed comparison unchanged; the windows and rows are not redistributed |
| Grid sensitivity of the curvature-only variant (Supplementary Material, Sections B.3 and A.3) | `curvature_grid_sensitivity.json`, `curvature_grid_sensitivity_rows.json`, `curvature_common_grid.json` | `analysis/curvature_grid_sensitivity.py`; all windows: `analysis/curvature_common_grid_run.py`, `analysis/curvature_common_grid_analyze.py` |
| Calendar sensitivity (Supplementary Material, Section B.6; Table S42) | `calendar_sensitivity/summary.json` | `calendar_sensitivity/` (see Re-run the experiments); window-weighted figures: `python analysis/calendar_window_weighted.py results/calendar_sensitivity` |
| Outcome-grid diagnostics (Supplementary Material, Section A.3, "Outcome grids": predictive mass beyond the count cap, omitted-loss bound at retail prior scale 2, Gaussian grid refinement; also the refinement sentence of Section A.4) | `numerical_diagnostics.json` | `analysis/check_numerical_diagnostics.py` (from the processed instances and the stored validation records; no experiment re-run) |
| Enlarged class deciding with no measurement (Supplementary Material, Section B.2, Table S6), EVSI minus always measuring the latest week (main text, Section 7.2; Supplementary Material, Sections B.1 and C.7), interval of the decision-first share (Supplementary Material, Section B.2); descriptive | `followup_contrasts.json` | `analysis/class_no_measurement_run.py`, then `analysis/followup_contrasts.py` |
| Distribution-free order on three information sets (Supplementary Material, Section C.7; main text, Section 9.1) | `empirical_quantile_baseline.json` | `analysis/empirical_quantile_baseline.py` (processed instances; the paired contrasts, the consistency checks and the list of one-measurement arms need the per-instance rows of `crossed_arms` and `dispersion_analysis` from the per-instance row archive, passed as `--retail-rows` and `--second-rows`; the further arms of `component_analysis`, the retail conditions of `dispersion_analysis` and the estimated-dispersion rows are passed as `--retail-extra-rows` and `--second-extra-rows`) |
| Grocery (Supplementary Material, Section C.1): the four reading rules, ratio A1/total and start weeks | `grocery.json` (rules, ratio, start weeks), `grocery_dispersion.json` (printed effects and intervals) | `analysis/analyze_grocery.py`, `analysis/analyze_grocery_dispersion.py` (from the grocery rows, see Grocery source); printed values `scripts/verify_three_source_values.py` |
| Grocery: Tables S20 and S21 and the other statements of Section C.1 (partial classes, measurement weeks, fixed-time systems, loss distribution, dispersion rule) | `grocery_dispersion.json` | `analysis/analyze_grocery_dispersion.py`; printed values `scripts/verify_three_source_values.py` |
| Fig. S9 and Fig. S7 (crossed effects at three cost ratios, on grocery and, in Fig. S7, with six initial weeks; M5 CA_1 panels j to l and m to p) | `cost_ratio_sensitivity.json`, `six_initial_weeks.json`, `grocery_dispersion.json`; M5 CA_1: `daf_reports.json` (2:1, 4:1, 9:1) and `m5.json` (six weeks) | as for those files |
| Fig. S4 (gift retail, weekly sales, grocery and M5 CA_1: NB size effects, measured weeks, sorted per-window loss differences of the class system) | `dispersion_analysis.json`, `six_initial_weeks.json`, `grocery_dispersion.json`, `m5.json` (NB(10) and class system with the intervals of `daf_reports.json`); per-window rows of `crossed_arms`, `component_analysis`, `dispersion_analysis`, `grocery`, `m5` | the per-window quantities are the `design_index` and `regret` fields of the rows |
| Fig. S5 (curves and horizontal lines; gift retail and weekly sales), Table S27 and Section C.8 (gift retail, weekly sales and grocery), and the corresponding statements of Section 9.1 of the main text | `quantile_information_curve.json` | `analysis/quantile_information_curve.py` (gift retail and weekly sales from the rows of the per-instance row archive, grocery from the grocery rows); printed values `scripts/verify_three_source_values.py` |
| Table S28, Section C.9, diamond of Fig. S5, statements of Section 9.1 of the main text on the full record | `full_record_orders.json` | `analysis/full_record_orders.py` (processed windows; the validity checks need the rows as above); printed values `scripts/verify_three_source_values.py` |
| Dispersion rule with six initial weeks for every system (Table S24 and Section 7.2 of the main text; Supplementary Material, Section C.3) | `six_initial_weeks.json` | `analysis/six_initial_weeks.py` (from the rows of `configs/six_initial_weeks.json` and the archived two-week rows) |
| Grocery six-week paragraph of Section C.3, Section C.4 (model family A on grocery and weekly sales), grocery panels of Fig. S4c (six weeks) and Fig. S7l | `gap_checks.json` | `analysis/analyze_gap_checks.py` (from the rows of `configs/grocery_no_seasonal.json`, `configs/weekly_no_seasonal.json`, `configs/grocery_six_initial_weeks.json`, `configs/grocery.json` and `configs/dispersion_analysis.json`) |
| Grocery rows of Tables S22 and S33 and of Fig. 2, grocery panels of Figs. S7 and S9, Section C.2 (grocery) | `grocery_cost_ratio.json` | `analysis/analyze_grocery_cost_ratio.py` (from the rows of `configs/grocery_cost_ratio.json`, which need the grocery windows; the 4:1 cells must equal `grocery.json`) |
| Table S22, Section C.2; row "Cost ratio" of Table S42 Section 7.5 of the main text and Supplementary Material, Section E.3 | `cost_ratio_sensitivity.json` | `analysis/cost_ratio_sensitivity.py` (from the rows of `configs/cost_ratio_sensitivity.json`; with `--reference results` the 4:1 cells must equal the stored main analyses); printed values `scripts/verify_three_source_values.py` |

`scripts/verify_reported_values.py` recomputes from the per-instance regrets of the synthetic comparison the mean regrets
and harm fractions of Table S16, the four primary contrasts with their 98.75% intervals (Table S16) and the interaction
estimand, compares them with `synthetic_comparison_summary.json`, and checks that the values reported from two result
files agree (Tables S5, S7 and S9 of the Supplementary Material, whose
values Table S24 of the Supplementary Material and Tables S32 and S35 repeat). `synthetic_comparison_test_regrets.jsonl.gz` is an order-preserving extract of these regrets (75,000 instance
records), built by `scripts/extract_synthetic_comparison.py` from the per-instance rows; `--synthetic-rows RUN_HOME` reads
the rows directly instead. For Table S15 the script re-applies the reading rules and the validity check of
`analysis/analyze_prelim_crossed.py` to the estimates stored in `prelim_crossed.json` and compares the labels, design
descriptors and qualifiers with the stored readings; it checks the identities D1 + G1 = total = G2 + D2, the
decision-first share, basis (b) as basis (a) rescaled by S_c/S_r, the population counts, the exact agreement with the
archived rows on the shared windows, the SHA-256 of the processed inputs, and the values quoted in the text. The
estimates and intervals themselves are recomputed from the per-instance rows (Recompute the analysis outputs below).

`scripts/verify_three_source_values.py` holds the printed values of Table S24 of the Supplementary Material and Tables S32 and S35 (gift retail,
weekly sales and, in Table S32, turbofan), of Tables S20 and S21 (grocery), S27 and S28 (gift retail, weekly sales and grocery) and S22
(cost ratios), of the
statements of Part C of the Supplementary Material on the grocery source, the distribution-free order and the nominal
models given the full record, and of the statements of Section 9.1 of the main text on the distribution-free order. It formats each stored value
as printed and compares, checks the
attribution identity behind Tables S21 and S32, and checks that values stored in two result files agree (S and the effect means of
the grocery source in `grocery.json` and `grocery_dispersion.json`; the reference systems of Table S27 against
`crossed_arms.json`, `dispersion_analysis.json`, `estimated_dispersion.json` and `grocery_dispersion.json`). The grocery
intervals printed in Table S21 and Section C.1 are those of `grocery_dispersion.json` (one resample matrix for every grocery
quantity); `grocery.json` holds the same means with the intervals of `analysis/analyze_grocery.py`, which differ by at most 0.3
percentage points of S.

## Recompute the headline real-data contrasts (seconds)

```
python scripts/verify_headline_rows.py
```

`results/headline_rows.json.gz` (about 75 kB) holds the per-window realised losses of the arms that enter the headline
contrasts: the 4,489 retail windows (no measurement, EVSI, the two crossed arms, BMA-EVSI, the size-10 nominal belief and
the window estimator of the dispersion) and the 1,554 windows of the second source (no measurement, EVSI, BMA-EVSI, the
size-10 nominal belief, the dispersion-only and curvature-only classes and the window estimator), keyed by `instance_id`
(product code, start week). The script recomputes from these losses alone the four crossed contrasts and the total of
Table S5 (gift retail column of Table S32) with their 98.75% intervals, the public-data BMA-EVSI contrast (H4), A1 and H9
(Tables S7 and S35), H16 to H19 and the second-source total (Tables S7, S32 and S35), H20 and H21 (Table S9;
Table S24), the scales S and the decision-gain and worst-decile summaries of Table S6, and compares every value with the file in `results/`. Each contrast is the paired difference of two arms divided
by the mean no-measurement loss of the same windows; each interval is a product-cluster bootstrap with 10,000 resamples. To
reproduce the intervals exactly, the extract stores, for each interval, the seed of its analysis and the shapes of the
random draws that analysis made before it; the script replays those draws and then resamples itself. The extract is built
from the per-instance rows by

```
python scripts/extract_headline_rows.py --crossed-arms DEP/crossed_arms --public-data DEP/public_data \
  --components DEP/component_analysis --dispersion DEP/dispersion_analysis --estimated OUT/ed_combined --out FILE.json.gz
```

(`OUT/ed_combined` as built in the next section but one), which checks every extracted value against `results/` and
writes a file equal to the shipped one.

## Per-instance rows

The per-instance rows of every experiment (one `rows.json` and `manifest.json` per job, about 2.5 GB uncompressed) are not
part of this package. They regenerate from the configurations and seeds (see Re-run the experiments and Determinism),
exactly except for the C-MAPSS rows when the engine instances are generated locally: their regrets are identical, but
some near-tied measurement choices and scores differ (DATA_NOTICE.md). They can be obtained through the journal editor
during review.
The archive holds one run home per experiment, named like the configurations: `synthetic_comparison_development`,
`synthetic_comparison_test`, `transition_map`, `public_data`, `crossed_arms`, `class_weight_learning`,
`component_analysis`, `dispersion_analysis`, `estimated_dispersion` (90 jobs), `estimated_dispersion_reexecuted`
(8 jobs, see Provenance (d)), `target_quantile` (90 jobs), `prelim_crossed` (166 jobs), `cost_ratio_sensitivity` (90 jobs) and `six_initial_weeks` (90 jobs). Each holds `runs/main/<config hash>/<job>/attempt_01/{rows.json,manifest.json}`.
The rows of the two grocery configurations (`grocery`, `grocery_dispersion`; 35 jobs each) are not in the archive, because
they would reveal the grocery data window by window; they regenerate exactly from the configurations once the windows are
built locally (see Grocery source).

The analysis scripts read the rows through `analysis/run_rows.py`, which stops with an error unless the run home holds a
single configuration folder and the last attempt of every job has a manifest with status `PASS`, is not a smoke run, and
has a `rows.json` matching the SHA-256 recorded in its manifest. `analyze_crossed_arms.py --reference` also stops without
writing an output if a consistency check against the public-data rows fails. The original estimated-dispersion run home
holds the 8 failed jobs and is therefore read only by `assemble_estimated_dispersion_jobs.py`.

## Recompute the analysis outputs from the per-instance rows (minutes each)

With `DEP` the archive folder and `OUT` a new folder, each command below writes a JSON file that equals the file of the
same name in `results/` (compare with `json.load`):

```
python analysis/analyze_transition_map_and_public_data.py DEP/transition_map --synthetic-only --out OUT/transition_map.json
python analysis/analyze_transition_map_and_public_data.py DEP/public_data --out OUT/public_data.json
python analysis/analyze_crossed_arms.py DEP/crossed_arms --reference DEP/public_data --out OUT/crossed_arms.json
python analysis/crossed_arms_factorial.py DEP/crossed_arms --out OUT/crossed_arms_factorial.json
python analysis/analyze_class_weight_learning.py DEP/class_weight_learning --out OUT/class_weight_learning.json
python analysis/analyze_components.py DEP/component_analysis --crossed-arms DEP/crossed_arms --out OUT/component_analysis.json
python analysis/analyze_dispersion.py DEP/dispersion_analysis --crossed-arms DEP/crossed_arms --components DEP/component_analysis --out OUT/dispersion_analysis.json
python analysis/dispersion_order_quantities.py DEP/dispersion_analysis --out OUT/dispersion_order_quantities.json
python analysis/assemble_estimated_dispersion_jobs.py DEP/estimated_dispersion DEP/estimated_dispersion_reexecuted OUT/ed_combined --report OUT/estimated_dispersion_job_assembly.json
python analysis/analyze_estimated_dispersion.py OUT/ed_combined --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --out OUT/estimated_dispersion.json
python analysis/curvature_grid_sensitivity.py --crossed-arms DEP/crossed_arms --components DEP/component_analysis --out OUT/grid --workers 4
python analysis/curvature_common_grid_run.py --components DEP/component_analysis --grid common --out OUT/grid/common.jsonl --workers 4
python analysis/curvature_common_grid_run.py --components DEP/component_analysis --grid own --out OUT/grid/own.jsonl --workers 4
python analysis/curvature_common_grid_analyze.py --common OUT/grid/common.jsonl --own OUT/grid/own.jsonl --crossed-arms DEP/crossed_arms --components DEP/component_analysis --out OUT/grid/curvature_common_grid.json
python analysis/class_no_measurement_run.py --crossed DEP/crossed_arms --components DEP/component_analysis --out OUT/class_none_rows.jsonl --workers 4
python analysis/followup_contrasts.py --crossed DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --public DEP/public_data --class-none OUT/class_none_rows.jsonl --out OUT/followup_contrasts.json
python scripts/extract_synthetic_comparison.py DEP/synthetic_comparison_test --out OUT/synthetic_comparison_test_regrets.jsonl.gz
python analysis/analyze_target_quantile.py DEP/target_quantile --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --out OUT/target_quantile.json
python analysis/analyze_prelim_crossed.py DEP/prelim_crossed --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --expect results/prelim_crossed.json --out OUT/prelim_crossed.json
python analysis/cost_ratio_sensitivity.py DEP/cost_ratio_sensitivity --reference results --out OUT/cost_ratio_sensitivity.json
python analysis/six_initial_weeks.py DEP/six_initial_weeks --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --estimated OUT/ed_combined --out OUT/six_initial_weeks.json
python analysis/empirical_quantile_baseline.py --retail-rows DEP/crossed_arms --second-rows DEP/dispersion_analysis --retail-extra-rows DEP/component_analysis DEP/dispersion_analysis OUT/ed_combined --second-extra-rows OUT/ed_combined --out OUT/empirical_quantile_baseline.json
```

The four outputs that use the grocery source need the grocery windows in `data/processed/` and the two grocery run homes
`RUN/grocery` and `RUN/grocery_dispersion` (see Grocery source):

```
python analysis/analyze_grocery.py RUN/grocery --out OUT/grocery.json
python analysis/analyze_grocery_cost_ratio.py RUN/grocery_cost_ratio --out OUT/grocery_cost_ratio.json
python analysis/analyze_grocery_dispersion.py --grocery RUN/grocery --grocery-dispersion RUN/grocery_dispersion --out OUT/grocery_dispersion.json
python analysis/quantile_information_curve.py --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --estimated OUT/ed_combined --grocery RUN/grocery --grocery-dispersion RUN/grocery_dispersion --out OUT/quantile_information_curve.json
python analysis/full_record_orders.py --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --grocery RUN/grocery --out OUT/full_record_orders.json --workers 4
```

The remaining outputs read the run homes of their own configurations (Re-run the experiments; `RUN/<configuration>`);
those that use the grocery or M5 source also need its windows in `data/processed/` (Grocery source, M5 source):

```
python analysis/fixed_last_week.py RUN/fixed_last_week --cost-ratio DEP/cost_ratio_sensitivity --grocery-cost-ratio RUN/grocery_cost_ratio --out OUT/fixed_last_week.json
python analysis/decision_structure.py --mean RUN/order_cost_mean --half RUN/order_cost_half --cost-ratio DEP/cost_ratio_sensitivity --grocery-cost-ratio RUN/grocery_cost_ratio --out OUT/order_cost.json
python analysis/synthetic_components.py --full RUN/synthetic_components_full --curvature RUN/synthetic_components_curvature --dispersion RUN/synthetic_components_dispersion --out OUT/synthetic_components.json
python analysis/grocery_extensions.py target-quantile --grocery RUN/grocery --runs RUN/grocery_target_quantile --out OUT/grocery_target_quantile.json
python analysis/grocery_extensions.py dispersion-grid --grocery RUN/grocery --runs RUN/grocery_dispersion_grid --out OUT/grocery_dispersion_grid.json
python analysis/analyze_m5.py --m5 RUN/m5 --dispersion RUN/m5_dispersion --cost-ratio RUN/m5_cost_ratio --six RUN/m5_six_initial_weeks --out OUT/m5.json
python analysis/fills_from_rows.py --crossed-arms DEP/crossed_arms --components DEP/component_analysis --dispersion DEP/dispersion_analysis --grocery RUN/grocery --out OUT/fills_from_rows.json
python analysis/class_none_sources.py --weekly DEP/dispersion_analysis --grocery RUN/grocery --out OUT/class_none_sources.json --workers 4
python analysis/weekly_start_weeks.py --dispersion DEP/dispersion_analysis --out OUT/weekly_start_weeks.json
python analysis/grocery_pair_rule.py --grocery RUN/grocery --grocery-dispersion RUN/grocery_dispersion --out OUT/grocery_pair_rule.json
python analysis/grocery_count_tails.py --out OUT/grocery_count_tails.json --workers 4
```

| Output | Where the paper uses it |
|---|---|
| `fixed_last_week.json` | Tables 6 and S34 and Section 7.2; Table S42 (row "Measurement"); Supplementary Material, Section B.1 ("Measurement fixed at the last candidate week") |
| `order_cost.json` | Table S42 (row "Order cost"); Supplementary Material, Sections C.6 and E.3 and Table S26 (readings: `daf/decision_structure_readings.py`, `order_cost_readings.json`) |
| `synthetic_components.json` | Section 7.6 and Table S49; Supplementary Material, Section B.8 ("Crossed comparison and partial classes in the synthetic tasks") |
| `grocery_target_quantile.json` | Supplementary Material, Section B.4, paragraph "Target model and order quantile" (grocery) |
| `grocery_dispersion_grid.json` | Supplementary Material, Section C.1 |
| `m5.json` | Tables 4 and S24 (M5 CA_1), Figs. S4 and S7 (M5 CA_1), Sections 7.1 and 7.2; Supplementary Material, Sections A.1 and C.5 and Tables S25 and S35 (M5 CA_1, last row) |
| `fills_from_rows.json` | Section 7.2 (same measurement in 87% of windows under the NB(10) nominal model); Supplementary Material, Section B.1 (EIG, targeted-EIG and maximin systems on weekly sales and grocery), Section B.3 (crossed comparison under the NB(10) nominal model on the three sources) and Section B.4, paragraph "Variance-to-mean ratio" (terciles, own-scale effects and median ratios) |
| `class_none_sources.json` | Supplementary Material, Section B.2, paragraph "The decision effect without measurement" (weekly sales and grocery) |
| `weekly_start_weeks.json` | Supplementary Material, Section B.4, paragraph "Weekly sales" (class system and decision effect by start week) |
| `grocery_pair_rule.json` | Table S24, row "Weeks 0 and 5", grocery column |
| `grocery_count_tails.json` | Supplementary Material, Section A.3, paragraph "Outcome grids" (grocery windows) |

`fixed_last_week.py` and `decision_structure.py` stop if the reproduced arms differ from the 4:1 rows of the cost-ratio
runs. The readings that the paper prints come from the rule table (`daf/`); the `reading` and `module_reading` fields of
the older result files (`order_cost.json`, `m5.json`, `gap_checks.json`, `fills_from_rows.json`) are point-estimate
summaries that the paper does not use.

`analyze_grocery_dispersion.py` compares its effect means with `results/grocery.json` (`--effects` to name another file).
The last command takes about 1.2 CPU-hours (20 minutes with 4 workers); the others take seconds to a minute.

For the grid sensitivity, `OUT/grid/curvature_grid_sensitivity.json` equals `results/curvature_grid_sensitivity.json`, and
the rows file equals `results/curvature_grid_sensitivity_rows.json` except for the per-window `elapsed_seconds`;
`OUT/grid/curvature_common_grid.json` equals `results/curvature_common_grid.json`.
`OUT/prelim_crossed.json` equals `results/prelim_crossed.json` except for `provenance`: the shipped file also records the
SHA-256 of the source manifest and of the code files of the development tree, which are not part of this package; `--expect` first checks that the `rows.json` hashes of the four run homes equal those it records. The
extract equals the shipped one after decompression. The two pre-decision cohort outputs are produced by the cohort
analysis itself (next section).

## Re-run the experiments (CPU-hours)

```
python scripts/run_jobs.py --config configs/NAME.json --out RUN_HOME --workers N
python scripts/run_jobs.py --code synthetic --config configs/synthetic_comparison_test.json --out RUN_HOME --workers N
```

`--code synthetic` is required for, and only accepted with, the two synthetic-comparison configurations. Job *i* evaluates
the *i*-th seed of the configuration and is written to `RUN_HOME/runs/main/<config hash>/job-NNN/attempt_01/`. `--jobs`
selects jobs (for example `--jobs 0,5-9`); `--tasks` and `--instances` are smoke options that mark the run as not a
reproduction run. Single-thread CPU budgets of the archived runs:

| Configuration | CPU-hours |
|---|---|
| `synthetic_comparison_development` | 28 |
| `synthetic_comparison_test` | 207 |
| `transition_map` | 145 |
| `public_data` | 58 |
| `crossed_arms` | 9 |
| `class_weight_learning` | 24 |
| `component_analysis` | 13 |
| `dispersion_analysis` | 167 |
| `estimated_dispersion` | 72 |
| `target_quantile` | 44 |
| `prelim_crossed` | 19 |
| `cost_ratio_sensitivity` | 71 |
| `grocery` | 5.4 |
| `grocery_dispersion` | 23.6 |
| `fixed_last_week` | 17.1 |
| `order_cost_mean` | 158.7 |
| `order_cost_half` | 62.8 |
| `synthetic_components_full` | 23.0 |
| `synthetic_components_curvature` | 3.5 |
| `synthetic_components_dispersion` | 10.0 |
| `grocery_target_quantile` | 28.6 |
| `grocery_dispersion_grid` | 30.9 |
| `m5` | 17.3 |
| `m5_dispersion` | 17.5 |
| `m5_cost_ratio` | 21.7 |
| `m5_six_initial_weeks` | 15.7 |
| `m5_TX_1` | 11.6 |
| `m5_WI_1` | 11.3 |
| `m5_fixed_last_week` | 8.7 |
| `prior_scales` | 673 (the grocery conditions of this configuration need the grocery windows; the paper reports gift retail and weekly sales) |

The `target_quantile` run (Table S11) took about 75 minutes of wall-clock time with 40 workers
(`--workers 40`); its 90 jobs evaluate the retail and second-source windows in blocks of 50 (seeds 99001 to 99090; the
second source has no windows after seed 99032). The `prelim_crossed` run (Table S15) took about 1 hour of wall-clock time
with 25 workers (`--workers 25`); its 166 jobs evaluate the 8,296 retail and 1,617 second-source windows admitted by the
pre-decision eligibility rule in blocks of 50 (seeds 99101 to 99266; the second source has no windows after seed 99133),
with the condition and arms of the crossed-arm analysis. The `cost_ratio_sensitivity` run (Table S22) evaluates the 4,489
retail and 1,554 second-source windows in the same blocks as `target_quantile` (seeds 99001 to 99090) under the Poisson
nominal belief with the crossed arms and under the NB(10) nominal belief, each at cost ratios 2:1, 4:1 and 9:1 (condition
key `cost`); it took about 3.5 hours of wall-clock time with 36 workers on a shared machine.

Pre-decision cohort (4 workers; about 3 minutes for the real-data run, which reads the raw files, and 9 minutes for the
synthetic run):

```
cd cohort
PYTHONPATH=src python -m cohort_analysis --mode scientific --config configs/scientific.json \
  --expected-config-sha256 2a3fc75d9ca7fd1c465187ca3952078aa4c9bd076400f8a3ca7a7eebae949cf6 --dataset both-real \
  --retail-raw RAW/online_retail_ii/online_retail_II.xlsx --stw-raw RAW/sales_transactions_weekly/Sales_Transactions_Dataset_Weekly.csv --out OUT_REAL
PYTHONPATH=src python -m cohort_analysis --mode scientific --config configs/scientific.json \
  --expected-config-sha256 2a3fc75d9ca7fd1c465187ca3952078aa4c9bd076400f8a3ca7a7eebae949cf6 --dataset synthetic --out OUT_SYNTHETIC
```

`OUT_REAL/analysis.json` and `OUT_SYNTHETIC/analysis.json` correspond to `results/pre_decision_cohort_real.json` and
`results/pre_decision_cohort_synthetic.json`.

Calendar sensitivity (about 10 CPU-minutes; the raw retail file must be in `data/raw/online_retail_ii/` of this package,
and `OUT` must be an absolute path below `CALENDAR_OUTPUT_ROOT`):

```
cd calendar_sensitivity
export CALENDAR_OUTPUT_ROOT=/abs/output/root PYTHONPATH=src
python -m calendar_sensitivity.cli manifest --raw ../data/raw/online_retail_ii/online_retail_II.xlsx --out $CALENDAR_OUTPUT_ROOT/manifest
python -m calendar_sensitivity.cli full --raw ../data/raw/online_retail_ii/online_retail_II.xlsx --manifest $CALENDAR_OUTPUT_ROOT/manifest/manifest.json --out $CALENDAR_OUTPUT_ROOT/full
```

`panel_manifest` and `manifest_sha256` of the new manifest equal those of `results/calendar_sensitivity/panel_manifest.json`,
and `full/summary.json` and `full/evaluated.jsonl` correspond to the files in `results/calendar_sensitivity/`. The fields
`code_sha256` and `config_sha256` record the files that produced the shipped manifest and therefore differ.

Processed data (requires the raw files; see `DATA_NOTICE.md`):

```
python scripts/prepare_real_data.py --raw-dir RAW --out OUT     # the three UCI files equal data/processed/ byte for byte;
                                                                # the C-MAPSS file: see DATA_NOTICE.md
python scripts/prepare_prelim_windows.py --raw-dir RAW --cohort-rows OUT_REAL/rows.partial.jsonl --out OUT2
```

The second command builds the two `*_prelim_instances.json` files (equal to those in `data/processed/` byte for byte). It
executes the eligibility code of the cohort analysis, checks that the cohort's sampler reproduces the windows and splits of
the cohort's real-data run (`OUT_REAL` of the cohort command in Re-run the experiments; the SHA-256 of its rows file is
pinned) and that every window shared with `data/processed/` has the same weekly counts, and writes nothing if a check fails.

## Grocery source

The grocery source (Hierarchical Sales Data; 1,722 windows of 117 products) is one of the demand sources of the main text
(crossed comparison, components, reference measurement rule, readings across settings and audit to deployment) and is
reported in detail in Part C of the Supplementary Material. It is evaluated with the same code, class, prior and loss as the other two demand sources. Its raw file and everything that reproduces it window by window are not part
of the package (`DATA_NOTICE.md`), so its results in `results/` are aggregates, and the chain from the raw file to these
aggregates is run locally in four steps:

```
bash scripts/fetch_grocery_data.sh RAW/hierarchical_sales_data                    # 1. download (public file, no login) and SHA-256 check
python scripts/prepare_grocery_windows.py --raw-dir RAW --out OUT                 # 2. build the windows (seconds) ...
cp OUT/grocery_instances.json data/processed/                                     #    ... and place them where the task reads them
python scripts/run_jobs.py --config configs/grocery.json --out RUN/grocery --workers N                        # 3. run: 5.4 CPU-hours
python scripts/run_jobs.py --config configs/grocery_dispersion.json --out RUN/grocery_dispersion --workers N  #         23.6 CPU-hours
python analysis/analyze_grocery.py RUN/grocery --out OUT/grocery.json             # 4. analyse (and the three further commands of
                                                                                  #    Recompute the analysis outputs)
```

The full run takes about 29 CPU-hours in total: 5.4 for the two conditions of `configs/grocery.json` (Poisson nominal
belief with the crossed arms; NB(10) nominal belief) and 23.6 for the six conditions of `configs/grocery_dispersion.json`
(NB(2), NB(5), NB(20), NB(50) nominal beliefs; curvature-only and dispersion-only class). Each configuration has 35 jobs
of 50 windows (seeds 98001 to 98035; the last job has 22 windows). The rows are deterministic, and the four output files
equal the files of the same name in `results/` (compare with `json.load`). The window file is recognised by its SHA-256
(`DATA_NOTICE.md`); `run.py --stage verify` ignores it, as it ignores the C-MAPSS instances.

The task `grocery` is registered in `src/acquisition_study/real.py` like the task of the second source (`retail_problem`
with another instance file) and listed in `DEMAND_TASKS` of `design.py`; without the window file it stops with a message
that names the two scripts.

## M5 source

The M5 source (M5 Forecasting - Accuracy, Walmart unit sales; 3,029 windows of 325 products of store CA_1) is a descriptive
check reported in Part C of the Supplementary Material. It is evaluated with the same code, class, prior and loss as the
other demand sources. The competition rules do not allow redistributing the data (`DATA_NOTICE.md`), so its results in
`results/` (`m5.json`) are aggregates, and the chain from the raw files to them is run locally:

```
python scripts/prepare_m5_windows.py --raw-dir RAW/m5 --out OUT      # 1. build the windows from the competition files (about 30 s) ...
cp OUT/m5_instances.json data/processed/                              #    ... and place them where the task reads them
python scripts/run_jobs.py --config configs/m5.json --out RUN/m5 --workers N                                       # 2. run
python scripts/run_jobs.py --config configs/m5_dispersion.json --out RUN/m5_dispersion --workers N
python scripts/run_jobs.py --config configs/m5_cost_ratio.json --out RUN/m5_cost_ratio --workers N
python scripts/run_jobs.py --config configs/m5_six_initial_weeks.json --out RUN/m5_six_initial_weeks --workers N
python analysis/analyze_m5.py --m5 RUN/m5 --dispersion RUN/m5_dispersion --cost-ratio RUN/m5_cost_ratio --six RUN/m5_six_initial_weeks --out OUT/m5.json   # 3. analyse
```

Each configuration has 61 jobs of 50 windows (seeds 98001 to 98061). `m5.json` holds the Poisson nominal system with the
crossed arms and the NB(10) nominal system; `m5_dispersion.json` the NB(2), NB(5), NB(20) and NB(50) nominal systems
(evaluated without the enlarged class) and the curvature-only and dispersion-only classes; `m5_cost_ratio.json` the 2:1 and
9:1 cells (the 4:1 cells are those of `m5.json`); `m5_six_initial_weeks.json` every nominal system with six initial weeks.
The task `m5` is registered in `src/acquisition_study/real.py` and listed in `DEMAND_TASKS` of `design.py`; without the
window file it stops with a message that names the script.

Stores TX_1 and WI_1 (Tables 5 and 6; Supplementary Material, Section D.3; transfer targets of Table 7) and the reference measurement rule
with the class deciding (Table 6; menu of the audit-to-deployment analysis) use the same window rule and the same task:

```
python scripts/prepare_m5_windows.py --raw-dir RAW/m5 --out OUT_TX --store TX_1   # 2,696 windows of 309 products
python scripts/prepare_m5_windows.py --raw-dir RAW/m5 --out OUT_WI --store WI_1   # 2,764 windows of 321 products
cp OUT_TX/m5_instances.json data/processed/                                       # the task m5 reads this file: place the
python scripts/run_jobs.py --config configs/m5_TX_1.json --out RUN/m5_TX_1 --workers N   # window file of the store you run
python scripts/run_jobs.py --config configs/m5_TX_1_dispersion.json --out RUN/m5_TX_1_dispersion --workers N
python scripts/run_jobs.py --config configs/m5_TX_1_cost_ratio.json --out RUN/m5_TX_1_cost_ratio --workers N
python scripts/run_jobs.py --config configs/m5_TX_1_fixed_last_week.json --out RUN/m5_TX_1_fixed_last_week --workers N
cp OUT_WI/m5_instances.json data/processed/
python scripts/run_jobs.py --config configs/m5_WI_1.json --out RUN/m5_WI_1 --workers N
python scripts/run_jobs.py --config configs/m5_WI_1_dispersion.json --out RUN/m5_WI_1_dispersion --workers N
python scripts/run_jobs.py --config configs/m5_WI_1_cost_ratio.json --out RUN/m5_WI_1_cost_ratio --workers N
python scripts/run_jobs.py --config configs/m5_WI_1_fixed_last_week.json --out RUN/m5_WI_1_fixed_last_week --workers N
cp OUT/m5_instances.json data/processed/                                          # CA_1 again
python scripts/run_jobs.py --config configs/m5_fixed_last_week.json --out RUN/m5_fixed_last_week --workers N
```

`configs/m5_TX_1.json` and `configs/m5_WI_1.json` are `configs/m5.json` with the seed list cut to the 54 and 56 blocks of
50 windows of these stores (seeds 98001 to 98054 and 98001 to 98056); `configs/m5_<store>_dispersion.json`,
`configs/m5_<store>_cost_ratio.json` and `configs/m5_<store>_fixed_last_week.json` cut `configs/m5_dispersion.json`,
`configs/m5_cost_ratio.json` and `configs/m5_fixed_last_week.json` in the same way. `configs/m5_fixed_last_week.json` is the Poisson
nominal condition of `configs/m5.json` with the extra arm `fixed8_bma_act` (condition `m5_ps1_fixed8`); its shared arms equal
the rows of `RUN/m5`, which `daf/rows_loader.py` checks. Their results are aggregates in `results/m5_stores.json`,
`results/m5_stores_cost_ratio.json` (2:1 and 9:1),
`results/daf_reports.json`, `results/audit_deploy.json` and `results/audit_deploy_ext.json` (next section).

## Rule table and audit

`daf/daf_report.py` implements the rule table of the paper (Table 2 of the main text; Supplementary Material, Section D.1;
`daf/RULE_TABLE.md`) and writes the DAF report: applicability, the crossed effects with 95% and 98.75% intervals, the module
reading, the flags, the variant and reference measurement rule readings, the recommended system and the report text. Every reading of the
paper is produced by it. It can be used on any loss table (`python daf/daf_report.py npz LOSSES.npz --S S --out FILE`;
one array of per-instance losses per system, named as in `MENU`, plus `clusters`).

The demand audits read the per-window losses of the run homes. Put the run homes (archive and locally run, named like the
configurations) in one or more folders `RUNS` and pass them with `--runs`; the names read are `crossed_arms`,
`component_analysis`, `dispersion_analysis`, `fixed_last_week`, `cost_ratio_sensitivity`, `six_initial_weeks`,
`weekly_no_seasonal`, `prior_scales`, `grocery`, `grocery_dispersion`, `grocery_cost_ratio`, `grocery_six_initial_weeks`,
`grocery_no_seasonal`, `m5`, `m5_dispersion`, `m5_cost_ratio`, `m5_six_initial_weeks`, `m5_fixed_last_week`, `m5_TX_1`,
`m5_WI_1` and, for `audit_deploy_ext.py`, `m5_TX_1_dispersion`, `m5_TX_1_cost_ratio`, `m5_TX_1_fixed_last_week` and the three
`m5_WI_1_*` homes (`python scripts/run_jobs.py --config configs/NAME.json --out RUNS/NAME`; `configs/prior_scales.json` holds the
prior scales 0.5 and 2 on gift retail, weekly sales and grocery, of which the paper reports the first two; 90 jobs, seeds
94001 to 94090). With the options of the section Structure variants below (without them the menu leaves out the structure
variants), each command writes a file equal to the file of the same name in `results/`:

```
python daf/run_reports.py --runs RUNS --out OUT                              # daf_reports.json, m5_stores.json, m5_stores_cost_ratio.json (seconds)
python daf/stability.py --runs RUNS --out OUT/stability.json                 # readings across settings (seconds)
python daf/audit_deploy.py --runs RUNS --out OUT/audit_deploy.json --workers 8   # audit to deployment, transfer (about 5 min)
python daf/audit_deploy_ext.py --runs RUNS --out OUT/audit_deploy_ext.json --workers 9   # M5 TX_1 and WI_1, nested menus (about 5 min)
python daf/decision_structure_readings.py --out OUT/order_cost_readings.json   # from results/order_cost.json
python daf/attribution_baselines.py --runs RUNS --runs-family-a RUNS_A --out OUT/attribution_baselines.json   # Table 9 (seconds)
```

`run_reports.py` stops without writing if a crossed effect differs from `cost_ratio_sensitivity.json`,
`grocery_cost_ratio.json` or `m5.json`, a reference measurement rule contrast from `fixed_last_week.json`, or a rounded value from the
printed values of Tables S32, S33 and S35; `stability.py` checks the six-week and model-family-A cells (setting `nosin`) against
`six_initial_weeks.json`, `gap_checks.json` and `m5.json` and the printed values of Table S40 (`--cells` selects other cells;
the default is the 23 cells of Table S40); `audit_deploy.py` checks its vectorised recommendation against `daf_report.audit`
at every audit step and against a loop implementation on the first two resamples. `audit_deploy_ext.py` uses the
functions of `audit_deploy.py` unchanged, so its gift retail, grocery and CA_1 policies equal `audit_deploy.json`; it
checks its recommendation against `daf_report.audit` at every audit step and that the recommendation on the full menu D
equals the DAF recommendation in every resample. In Table S39 and Fig. 5, paper menus 1, 2 and 3 correspond to stored menus B, C and D
(`nested_menus` in `audit_deploy_ext.json`), respectively; stored menu A holds the two complete systems only.

| Paper item | Values in (`results/`) | Recomputed by |
|---|---|---|
| Tables 5 (grocery and M5 CA_1 rows), S32 and S33 (grocery and M5 CA_1) and S35 (M5 CA_1 column); Figs. 2, 3c, S6, S7 and S9 (CA_1); Tables 6 and S34 (mean losses: `mean_loss_over_S`; scored measurement rule minus last candidate week and reading: `reference_rule`, per source at 4:1); Supplementary Material, Sections D.1 and D.2 and Tables S25 (intervals of the contrasts that the M5 CA_1 report also gives) and S30 | `daf_reports.json` | `daf/run_reports.py` |
| Tables 5, 6, S32 and S34 and Figs. 2 and S6 (M5 TX_1, WI_1); Supplementary Material, Section D.3 and Table S31 (TX_1, WI_1; CA_1 from `daf_reports.json`) | `m5_stores.json` | `daf/run_reports.py` |
| Fig. 2 and Table S33 (M5 TX_1, WI_1 at 2:1 and 9:1) | `m5_stores_cost_ratio.json` | `daf/run_reports.py` |
| Section 7.5; Supplementary Material, Sections E.1 and E.2, Tables S46 and S47 (selection stability under resampling; recommended system at margins of 1, 2, 3 and 5% of S) | `selection_margin.json` (`data_sets.<data set>.stability`, `.delta`); model family A: `family_A/selection_margin.json` | `daf/selection_margin.py` (about 1 min) |
| Section 7.5; Supplementary Material, Sections D.8 and E.3, Tables S40 and S41 | `stability.json` (M5 TX_1 and WI_1: `m5_stores.json`, `m5_stores_cost_ratio.json`) | `daf/stability.py` |
| Fig. 5 and Table 7 (transfer); Section 7.3; Supplementary Material, Section D.7, Table S38 and Fig. S8 | `audit_deploy.json` (`temporal`, `transfer`) | `daf/audit_deploy.py` |
| Fig. 5 (M5 TX_1, WI_1; nested menus 1, 2 and 3 of panels a and c); Section 7.3 (TX_1, WI_1; nested menus); Supplementary Material, Section D.7, Tables S38 (TX_1, WI_1) and S39 and Fig. S8 (TX_1, WI_1) | `audit_deploy_ext.json` (`temporal`) | `daf/audit_deploy_ext.py` |
| Readings of Table S26 (Supplementary Material, Section C.6) | `order_cost_readings.json` | `daf/decision_structure_readings.py` |
| Table 8; Section 7.4; Supplementary Material, Section D.5 (settings tuned in time order, 20 calibration draws) | `gas_tuning/gas_draws_tuned.json` (`by_price`: 0.005, 0.01) | `gas/tune_run.py`, `gas/build_losses.py`, `gas/analyze_draws.py` (section Gas-sensor array) |
| Supplementary Material, Section D.5 and Table S36 (tuned settings, first calibration draw) | `gas_tuning/gas_first_draw_tuned.json` (`main`: price 0.005; `full_by_price`: 0.01) | `gas/analyze.py` on the tuned losses (section Gas-sensor array) |
| Supplementary Material, Section D.5, Rolling audits (tuned settings) | `gas_tuning/gas_rolling_tuned.json` (`by_price`) | `gas/rolling.py` on the tuned losses |
| Supplementary Material, Section D.5, Hyperparameters tuned in time order (settings chosen, errors on the audit batch) and the second tuning scheme | `gas_tuning/tuning_summary.json`, `gas_tuning/grid_meta.json`; `gas_tuning/gas_draws_tuned_shared.json` | `gas/tune_run.py`, `gas/build_losses.py`, `gas/analyze_draws.py` |
| Supplementary Material, Section D.5, Fixed settings, and Table S45 | `gas_draws.json` (`by_price`), `gas.json`, `gas_rolling.json` (fixed settings, release v1.0); the fixed settings evaluated inside the tuning grid: `gas_tuning/gas_draws_default.json`, `gas_tuning/gas_rolling_default.json` | `gas/run.py`, `gas/analyze.py`, `gas/analyze_draws.py`, `gas/rolling.py` (section Gas-sensor array) |
| Table 9 and Section 9.3 of the main text (Shapley values and greedy ablation path; interaction on four sources under both model families) | `attribution_baselines.json` (`table_11`, `interaction_all_sources`) | `daf/attribution_baselines.py --runs RUNS --runs-family-a RUNS_A` (seconds) |
| Supplementary Material, Section D.6 and Table S37 | `runtime.json` | `analysis/runtime_benchmark.py` |

Table 7 (both model families) takes the transfer means from `audit_deploy.json` (`transfer`) and the intervals from the
target's report (`daf_reports.json`; M5 TX_1 and WI_1: `m5_stores.json`): the hindsight column uses the `minus_nominal`
interval of the system named in `transfer.targets.<target>.oracle.system`, held fixed, and the last column the `minus_class`
interval of the recommended system. The field `oracle.interval95` of `audit_deploy.json` reselects the best system in every
resample and is not the interval printed in Table 7.

For M5 TX_1 and WI_1 at 4:1 the menus differ between analyses: the full-sample reports (`m5_stores.json`) hold 10 systems
under model family B and 9 under model family A, the transfer menus 9 and 8, and the comparison on later records
(`audit_deploy_ext.json`) 12 and 11 (Supplementary Material, Section D.1). The dispersion-only and curvature-only contrasts
of TX_1 and WI_1 in Table S35 and Fig. 4 come from a separate component analysis that this package does not include.

The intervals of CA_1 in Table S31 are those of Section C.5, which prints the same report (Supplementary Material,
Section D.3).

## Two incumbent model families

The paper audits the recorded-demand upgrades under two incumbent model families (Section 6.2 of the main text). Model
family B, the setting of every configuration in `configs/`, includes the within-window periodic term gamma sin(2 pi t) in the
nominal model and in every member of the enlarged class; model family A omits it (`"no_seasonal": true` in a condition, as
in `configs/weekly_no_seasonal.json` and `configs/grocery_no_seasonal.json`). Windows, losses, seeds, margin, reading levels
and rule table are the same. With two initial weeks so is the no-measurement loss S, because the term vanishes at the
initial weeks and at the target week; with six initial weeks each family has its own S (Tables S40 and S44), and Section
C.3 and Fig. S7 keep the two-week S for their six-week comparisons.

`results/family_A/` holds the outputs of the analysis scripts of this package on the rows of model family A, under the file
and key names of `results/`: `crossed_arms.json`, `component_analysis.json`, `dispersion_analysis.json`,
`cost_ratio_sensitivity.json`, `grocery_cost_ratio.json`, `six_initial_weeks.json`, `gap_checks.json`, `fixed_last_week.json`,
`m5.json`, `daf_reports.json`, `m5_stores.json`, `m5_stores_cost_ratio.json`, `audit_deploy.json`, `audit_deploy_ext.json`, `stability.json`,
`selection_margin.json` and `runtime.json`. In this model family the setting `nosin` of `stability.json` is the reference specification itself and is not
reported, and the transferred system of `audit_deploy.json` is stored under `recommended`.

| Paper item (model family A) | Values in `results/family_A/` |
|---|---|
| Table 5 (gift retail, weekly sales); Fig. 3a | `crossed_arms.json`, `component_analysis.json`, `dispersion_analysis.json` |
| Table 5 (grocery, M5), Fig. 2, Table 6, Table S41, Tables S30, S33 and S34 (model family A blocks); Section 7.1 (M5) | `daf_reports.json`, `m5_stores.json`, `m5_stores_cost_ratio.json` |
| Fig. S9 (open markers) | `cost_ratio_sensitivity.json`, `grocery_cost_ratio.json`, `daf_reports.json` |
| Fig. 5a and b, Fig. S8 (open markers), Tables S39 (model family A block) and S43 | `audit_deploy.json`, `audit_deploy_ext.json` |
| Table 7 (model family A rows) | `audit_deploy.json` (`transfer`), `daf_reports.json`, `m5_stores.json`, `dispersion_analysis.json` |
| Tables S46 and S47 (model family A rows) | `selection_margin.json` |
| Tables S41 and S44 (model family A) | `stability.json` (M5 TX_1 and WI_1: `m5_stores.json`, `m5_stores_cost_ratio.json`) |
| Table S37 (model family A columns) | `runtime.json` (recomputed with `--family A`, section Computing time) |
| Section C.4 | `gap_checks.json` (also the cells `without_seasonal` of `results/gap_checks.json`) |

To recompute them, add `"no_seasonal": true` to every recorded-demand condition of copies of the configurations named in
the sections above, run them into a separate folder `RUNS_A` with the same run-home names, and run the commands of the
sections Recompute the analysis outputs and Rule table and audit on those rows. `daf/run_reports.py` and `daf/stability.py`
take `--family A`, which compares their outputs with the files of `results/family_A/` instead of `results/` and skips the
comparison with the printed values of model family B.

### Structure variants

The structure variants remove one term of the log demand rate of the Poisson nominal model (Section 4.2 of the main text;
complexity orders 5 and 6 of `MENU` in `daf/daf_report.py`; Supplementary Material, Table S29): `nominal without the trend`
and, in model family B, `nominal without the periodic term`, which is the nominal system of model family A. A condition with
`"no_trend": true` restricts the prior grid of the nominal model to the trend coefficient beta = 0
(`src/acquisition_study/real.py`). The analysis scripts read the rows of the variants from separate folders with the run-home
names of `RUNS`, built from the configurations of `configs/structure_variants/`, which are copies of the Poisson nominal
conditions of the configurations named in the previous section with the flag added (`dispersion_analysis.json` cut to the
32 seeds that hold weekly sales windows):

```
python scripts/run_jobs.py --config configs/structure_variants/no_trend/NAME.json --out RUNS_T/NAME            # model family B without the trend
python scripts/run_jobs.py --config configs/structure_variants/family_A_no_trend/NAME.json --out RUNS_AT/NAME  # model family A without the trend
```

for NAME in `crossed_arms`, `dispersion_analysis`, `cost_ratio_sensitivity`, `grocery`, `grocery_cost_ratio`, `m5`,
`m5_cost_ratio`, `m5_TX_1`, `m5_TX_1_cost_ratio`, `m5_WI_1` and `m5_WI_1_cost_ratio`. The variants enter the reports at the
three cost ratios with the reference prior and two initial weeks, and the trend variant of model family A also the setting
`nosin` of `stability.py`. The files of `results/` and `results/family_A/` are written by

```
V="--trend-runs RUNS_T --periodic-runs RUNS_A --trend-runs-family-a RUNS_AT"
python daf/run_reports.py --runs RUNS $V --out OUT
python daf/stability.py --runs RUNS $V --out OUT/stability.json
python daf/audit_deploy.py --runs RUNS $V --out OUT/audit_deploy.json --workers 8
python daf/audit_deploy_ext.py --runs RUNS $V --out OUT/audit_deploy_ext.json --workers 9
python daf/selection_margin.py --runs RUNS $V --out OUT/selection_margin.json --workers 6
python daf/run_reports.py --family A --runs RUNS_A --trend-runs RUNS_AT --out OUT_A
python daf/stability.py --family A --runs RUNS_A --trend-runs RUNS_AT --out OUT_A/stability.json
python daf/audit_deploy.py --runs RUNS_A --trend-runs RUNS_AT --out OUT_A/audit_deploy.json --workers 8
python daf/audit_deploy_ext.py --runs RUNS_A --trend-runs RUNS_AT --out OUT_A/audit_deploy_ext.json --workers 9
python daf/selection_margin.py --family A --runs RUNS_A --trend-runs RUNS_AT --out OUT_A/selection_margin.json --workers 6
```

Without these options the scripts audit the menu without the structure variants.

## Computing time

```
taskset -c CORE python analysis/runtime_benchmark.py run --windows 200 --reps 3 --shard k --nshards n --raw WORK/shard_k.json   # one per core
python analysis/runtime_benchmark.py summarize WORK/shard_*.json --out OUT/runtime.json
```

For model family A (`results/family_A/runtime.json`) add `--family A` to every `run` command and use separate `WORK` and
`OUT` folders; the conditions then carry `"no_seasonal": true`, and `summarize` refuses shards of different families.

The benchmark times the nine systems of `runtime.json` (not last week x NB(10) and the structure variants) on the 200 windows with the smallest SHA-256 digests of the
window identifier, three repetitions per window, one thread per process and each process on its own idle core; data
loading is not timed. The stand-alone systems are checked against the study implementation (`checks`). The shipped file
was measured on 14 single cores of an AMD EPYC 9124 processor (about 7 CPU-hours), the file of model family A on 8 single
cores of an AMD EPYC 9355 processor; times on other hardware differ.

## Gas-sensor array

The gas-sensor analysis (Section 7.4 of the main text; Supplementary Material, Section D.5) uses the UCI Gas Sensor Array
Drift at Different Concentrations data (CC BY 4.0), which are downloaded by an included script and not redistributed
(`DATA_NOTICE.md`). The paper reports the classifiers with settings tuned in time order (Table 8 of the main text, Table
S36; subsection Settings tuned in time order below) and, in Table S45 of the Supplementary Material, with fixed settings.
The chain below gives the fixed settings. Its result file `results/gas.json` holds the audit of batch 7, the deployment on batches 8 to 10 and the
policies at the prices 0.005 and 0.01 per sensor read for one draw of the calibration exposures; `results/gas_draws.json`
holds the same policies over 20 draws. The chain (about a minute each with 8 workers):

```
bash scripts/fetch_gas_data.sh RAW/gas                                                   # 1. download and SHA-256 check
python gas/build.py --zip RAW/gas/gas270.zip --out WORK/gas270.npz                      # 2. parse (seconds)
python gas/run.py --data WORK/gas270.npz --out WORK/losses.npz --meta WORK/run_meta.json --n-jobs 8   # 3. fit and score
python gas/analyze.py --losses WORK/losses.npz --meta WORK/run_meta.json --out OUT/gas.json          # 4. audit and deploy
python gas/run.py --data WORK/gas270.npz --out WORK/losses_draws.npz --meta WORK/run_meta_draws.json --n-jobs 8 \
    --seeds $(seq 261130 261149)                                                         # 5. fit and score, 20 draws
python gas/analyze_draws.py --losses WORK/losses_draws.npz --meta WORK/run_meta_draws.json --data WORK/gas270.npz \
    --out OUT/gas_draws.json --workers 8                                                 # 6. policies over the draws
python gas/rolling.py --losses WORK/losses_draws.npz --meta WORK/run_meta_draws.json --out OUT/gas_rolling.json  # 7. rolling audits
```

`gas/run.py` refits, for each target batch, the logistic regression and the support vector machine on all earlier batches
and ten labelled exposures per gas of the target batch (seed 261130), once per candidate measurement, and scores the
measurement rules on the previous batch; it checks that the confidence of the cascade uses group A only (permutation of
the other features) and that the scalers see training rows only. `gas/analyze.py` evaluates the systems, the DAF report of
batch 7 (`daf/daf_report.py` with the gas menu, S = 1, margin 0.01) and the policies, with 10,000 resamples of exposures
within batches. With scikit-learn 1.5.2 the output equals `results/gas.json`. `gas/analyze_draws.py` repeats the audit and
the policy choices for each draw (seeds 261130 to 261149; the first is the draw of `gas.json`), evaluates each draw's choices
on batches 8 to 10 and reports means over the draws: the pooled deployment loss of every policy, the differences between
policies, the crossed effects of the audit batch and of the deployment batches with the readings of their means, and the
fraction of draws in which each system is chosen. Its intervals resample exposures within batches over all exposures of a
batch, with one resample shared by every draw (10,000 resamples), and, as a second interval, also resample the draws; the
readings of the means use this second interval (`ci95_two_stage`, recorded as `ci_source`), which Table 8 prints.
With scikit-learn 1.5.2 the output equals `results/gas_draws.json`.
`gas/rolling.py` audits each of batches 7, 8 and 9 for each draw and deploys each policy's choice on the next batch; its
output equals `results/gas_rolling.json`.

### Settings tuned in time order

`gas/tune_run.py` fits every model of `gas/run.py` (20 draws, batches 5 to 10, five candidates) with every setting of two
grids: the inverse regularization strength C in {1, 0.01, 0.1, 10, 100} of the logistic regression, and C in
{10, 1, 100, 1000} with the kernel width gamma in {1, 0.1, 0.3, 3}/p of the support vector machine (p standardized
features; gamma = 1/p is the scikit-learn default `scale`); the first entry of each grid is the fixed setting of
`gas/run.py`. `gas/build_losses.py` writes one losses file per protocol in the format of `gas/run.py`: `tuned` (Table 8),
in which every fit for batch u uses the setting with the lowest error on batch u-1 of the model fitted before batch u-1
(ties to the earlier grid entry), `tuned_shared` (the second tuning scheme of Section D.5) and `default` (the fixed
settings inside the grid). The analyses of the chain above then run on these files unchanged:

```
python gas/tune_run.py --data WORK/gas270.npz --out WORK/grid.npz --meta WORK/grid_meta.json --n-jobs 32   # 12,600 fits (about 20 minutes with 32 workers)
python gas/build_losses.py --grid WORK/grid.npz --grid-meta WORK/grid_meta.json --work WORK --summary OUT/tuning_summary.json
for p in tuned tuned_shared default; do
  python gas/analyze_draws.py --losses WORK/losses_$p.npz --meta WORK/meta_$p.json --data WORK/gas270.npz --out OUT/gas_draws_$p.json --workers 8
  python gas/rolling.py --losses WORK/losses_$p.npz --meta WORK/meta_$p.json --out OUT/gas_rolling_$p.json
done
python gas/analyze.py --losses WORK/losses_tuned.npz --meta WORK/meta_tuned.json --out OUT/gas_first_draw_tuned.json   # Table S36
```

With scikit-learn 1.5.2 the outputs equal the files of `results/gas_tuning/`. In the losses files of the tuning grid the
leakage and scaler checks of `gas/run.py` are not repeated (`leakage_check_ok` and `scaler_train_only_ok` are null); the
fits use the split and features of `gas/run.py`. The fixed settings evaluated inside the grid (`default`) give the same
readings as `results/gas_draws.json` with nearly the same values, a few predictions of the logistic regression differing
between the two runs (Supplementary Material, Section D.5, Fixed settings).

## Second decision structure and fixed measurement

`configs/order_cost_mean.json` and `configs/order_cost_half.json` evaluate gift retail, weekly sales and grocery at 4:1 with an
initial stock and a fixed order cost (condition keys `initial_stock_rule`: `round_mean_d0` or `round_half_mean_d0`, the
mean or half the mean of weeks 0 and 5 rounded half up; `fixed_order_cost`: 0.1 or 0.3 times the newsvendor S of the
source). The loss of order q is `fixed_order_cost * 1[q > 0] + (x0 + q - D)^+ + 4 (D - x0 - q)^+` in every model and in
the realized loss; rows record `initial_stock`. `configs/fixed_last_week.json` adds the arm `fixed8_bma_act` (measurement
fixed at week 14, the class decides; condition key `extra_arms`). Without these keys the code path is unchanged.

## Glossary of keys

Rows, configurations and results use short keys. They are data keys and must not be renamed, because the analysis
scripts match on them.

| Key | Meaning in the paper |
|---|---|
| `none`, `random` | no measurement; random design |
| `full_eig`, `targeted_eig` | full EIG; targeted EIG |
| `evsi` | EVSI of the primary belief |
| `robust_eig`, `robust_evsi` | robust-EIG; maximin-EVSI over the enlarged class |
| `bma_evsi` | BMA-EVSI (Bayes criterion over the enlarged class) |
| `evsi_design_bma_act`, `bma_design_evsi_act` | crossed arms: EVSI design with the enlarged class deciding; BMA design with the primary belief deciding |
| `true_model_bayes`, `full_eig_correct` | true-model Bayes; full EIG of the correct belief (interaction estimand) |
| `full_information`, `fixed_J` | full-information reference; fixed design `J` |
| `ep_L`, `ep_H<eta>`, `ep_A<eta>` | class-weight learning by empirical Bayes (likelihood), loss hedge, and overconfidence penalty (rule key `audit`) with weight `eta` |
| `inv_*`, `m_*` | synthetic inventory and maintenance conditions (`k` = true curvature, `ps` = prior scale, `pc` = prior concentration, `s`/`sens` = sensor noise, `nb` = negative-binomial size, `c` = cost ratio, `m_k0_prior_tilt` = tilted prior) |
| `retail_ps<scale>`, `turbofan_pc<c>` | public-data conditions by prior scale or prior concentration |
| `retail_nbnom`, `retail_curv`, `retail_disp`, `retail_nosin`, `retail_nosin_nbnom` | component analysis: NB(10) primary belief; curvature-only class; dispersion-only class; model family A, without the within-window periodic term (with Poisson or NB primary) |
| `retail_nb<s>`, `retail_dispgrid`, `stw_*` | dispersion analysis: NB(s) primary belief; class over dispersion values; same conditions on the second demand source |
| `retail_hat_w`, `retail_hat_h`, `diff_window`, `diff_history` | estimated dispersion with the window estimator and the window-plus-history estimator |
| `retail_nbtgt10`, `retail_ptgt10`, `retail_qgrid` (and `stw_*`) | Table S11: variant A (NB(10) observation and target model); variant A0 (Poisson observation, NB(10) target model); variant B (Poisson belief ordering at a quantile of its posterior predictive) |
| `target_size`, `order_quantile_grid`, `order_by_quantile`, `loss_by_quantile` | dispersion of the target model in the terminal loss (configuration and row key); grid of order quantiles recorded for variant B; per-quantile orders and realized losses (row keys) |
| `stw` | second demand source (UCI Sales Transactions Weekly) |
| `grocery` | grocery source (Hierarchical Sales Data); `grocery_ps1`, `grocery_nb<s>`, `grocery_curv`, `grocery_disp`: the conditions of `retail_ps1`, `retail_nb<s>`, `retail_curv`, `retail_disp` on this source |
| `rules` (`R1_total_meets`, `R2_D1_meets`, `R3_A1_meets`, `R4_A2_within_5pct`), `overall` | `grocery.json`: flags of the four leading contrasts of Section C.1 of the Supplementary Material (total effect, decision effect, NB(10) contrast, class minus NB(10) nominal belief) at 5% of S (`analysis/analyze_grocery.py`); the paper reports the contrasts and their intervals |
| `cells`, `cost_ratio`, `critical_fractile`, `nb`, `class_minus_nb`, `nb_no_measurement`, `class_vs_nominal`, `share_orders_at_largest_order`, `checks_against_main_analysis` | keys of `cost_ratio_sensitivity.json`: one cell per source and cost ratio; NB(10) nominal system minus Poisson nominal system (with and without measurement); class system minus NB(10) nominal system; shares of windows in which the class system is better, equal or worse; share of orders equal to 200; comparison of the 4:1 cells with the main analyses |
| `window_W`, `history_H_secondary`, `E_B`, `B_E`, `fixed_t09_poisson`, `poisson_evsi`, `nb10_evsi`, `window_estimator_evsi` | keys of `grocery_dispersion.json` and `quantile_information_curve.json`: window estimator and window-plus-history estimator of the dispersion; crossed arms `evsi_design_bma_act` and `bma_design_evsi_act`; fixed design at t = .9 (week 14) under the Poisson belief; EVSI under the Poisson belief, the NB(10) belief and the window estimator |
| `most_recent`, `initial_history`, `first_n`, `stable_n` | `quantile_information_curve.json`: information sets weeks 15-n..14 and weeks 0..n-1; smallest n at which the order is at or below a reference arm, and smallest n from which this holds for every larger n |
| `w0_14`, `w0_5`, `w0_5_14`, `w0_5only`; `poisson_target`, `nb_target`; `saa` | `full_record_orders.json`: sets of initial weeks (0..14; 0..5; 0..5 and 14; 0 and 5); target model in the terminal loss (Poisson, as in the headline analyses, or NB(r)); the empirical 0.8-quantile order of the same weeks |
| `retail_gt200` | the 50 windows excluded because the target exceeds the action set |
| `retail_prelim`, `stw_prelim` (`*_prelim_ps1`) | Table S15: all windows admitted by the pre-decision eligibility rule, with the crossed-arm condition `retail_ps1` (`stw_ps1`) |
| `in_cohort`, `cohort_split`, `in_main`, `in_gt200` | Table S15 window flags: in the evaluated cohort sample and its split; among the windows of `retail_instances.json` / `stw_instances.json` or `retail_gt200_instances.json` |
| `R1` to `R6`, `R4a`/`R4b`; `both`, `class_only`, `nominal_only`, `none_detected` | Table S15 decision labels and design descriptors (reading rules in `analysis/analyze_prelim_crossed.py`) |
| cohort `P`, `N`, `main`, `constant` | Poisson belief; NB(10) belief; calibrated switch; calibration-selected constant |

Some fixed literals are inputs of the computation and are kept verbatim: the experiment dispatch value in the
configurations, the hash salt of the product splits (`PREFIX` in `cohort/src/cohort_analysis/data.py`, recorded in the
`hash_prefix` field of the calendar configuration), the `shard:` and `split:` salts in `episodic.py`, and
the keys of the result files (written by the analysis scripts). Changing any of them changes the splits or breaks the
comparison with `results/`.

Internal labels. The value `daf` of the `topic` field of the configurations, the `protocol_id` value
`calendar-sensitivity-v0.3` of the calendar configuration, the hash salt of the product splits and the labels `v5`, `v7`, `v9` and `v10`
in the code are fixed study labels with no meaning for the reader: `v5` is the experiment dispatch value of the
configurations and the import alias of `design.py`; `v7`, `v9` and `v10` name the run homes of the crossed-arm,
component and dispersion analyses in the analysis scripts.

## Terms used in the paper and identifiers used in the package

The paper uses one fixed term for each concept; the code, the configurations and the result files keep the identifiers
under which the analyses were run. The table maps one to the other. The identifiers are not renamed, because the analysis
scripts match on the keys.

| Term in the paper | Identifier or wording in the package |
|---|---|
| model | "belief" (`belief`, `Belief`) |
| nominal model; Poisson nominal model; NB(r) nominal model | "primary belief", "nominal belief" (`belief`, `primary`); `belief_size` absent or `null`; `belief_size: r` (conditions `*_nb<r>`, `retail_nbnom` for r = 10) |
| dispersed likelihood; size r | negative-binomial observation likelihood; `size`, `belief_size`, `robust_sizes` (`null` = Poisson) |
| enlarged class (the class); member | "enlarged class", "robust" model set (`robust_kappas` x `robust_sizes`); `robust_k<kappa>_s<size>` |
| curvature-only class; dispersion-only class; dispersion-grid class | conditions `*_curv`; `*_disp`; `*_dispgrid` |
| model family A (without the within-window periodic term); model family B (with it) | `no_seasonal: true` / absent; conditions `retail_nosin`, `retail_nosin_nbnom`; setting `nosin`; `results/family_A/` |
| curvature; prior scale; prior concentration | `kappa` (`belief_kappa`, `robust_kappas`, `k` in condition names); `prior_scale` (`ps`); `prior_concentration` (`pc`) |
| measurement rule; measurement criterion | "design" (`design`, `design_index`); "acquisition score" (`score`) |
| candidate measurement (week 6 to 14) | "design", "candidate"; `design_index` 0 to 8, task time t = .1 to .9 |
| decision model; action | "decision belief", "terminal decision", "act"; `action` (order quantity; defer or replace) |
| initial data X_0 | "D0", `d0` (weeks 0 and 5) |
| instance, window; product | `instance_id` (product code, start week); "product code", "StockCode", "SKU", "cluster" (`stock_code`) |
| realized loss (recorded data); regret (synthetic tasks) | `regret` in the rows (on recorded data the realised loss); "realised loss" |
| no-measurement loss S | `S` (`S0` in some outputs); mean `none` loss of the Poisson condition |
| development scale S_d; training scale S_train | `scale_S` under `locked`; `S_train` (cohort) |
| nominal system (N/N); Poisson nominal system; NB(r) nominal system | arm `evsi` ("EVSI", "Poisson EVSI", "NB(r) EVSI"; `poisson_evsi`, `nb10_evsi`) |
| class system (C/C); curvature-only and dispersion-only class system | arm `bma_evsi` ("BMA-EVSI") of the condition with that class |
| nominal system without the trend; nominal system without the periodic term (structure variants) | `MENU` names `nominal without the trend`, `nominal without the periodic term`; condition flag `no_trend: true`; rows of model family A (`no_seasonal: true`); options `--trend-runs`, `--periodic-runs`, `--trend-runs-family-a` |
| crossed system N/C (nominal measurement, class decides) | arm `evsi_design_bma_act` (`E_B`, "E/B") |
| crossed system C/N (class measurement, nominal model decides) | arm `bma_design_evsi_act` (`B_E`, "B/E") |
| no-measurement system; no-measurement class system | arm `none`; `class_none` (`analysis/class_no_measurement_run.py`) |
| random system; fixed-time system (last candidate week) | arms `random`; `fixed_<j>`, j = 0 to 8 for weeks 6 to 14 (`fixed_8`, `fixed_t09_poisson`) |
| EIG system; targeted-EIG system | arms `full_eig`; `targeted_eig` |
| maximin system (criterion maximin-EVSI); robust-EIG system | arms `robust_evsi`; `robust_eig` |
| true-model system | arm `true_model_bayes` |
| distribution-free order (sample-average-approximation order) | `saa_order`, `saa`; "SAA order", "empirical 0.8-quantile", "distribution-free comparator" (`analysis/empirical_quantile_baseline.py`) |
| total effect | `total` |
| total-effect readings gain, margin unresolved; harm, margin unresolved | `gain within margin`; `harm within margin` (`total_status` in the result files and the report text; display names only, `daf/RULE_TABLE.md`) |
| reading reference measurement rule suffices | `reference rule suffices` (`status` under `reference_rule` in the reports and the report text; display name only, `daf/RULE_TABLE.md`) |
| decision effect D_N (nominal measurement held fixed) | `D1` |
| decision effect D_C (class measurement held fixed) | `D2` |
| measurement effect G_N (nominal model decides) | `G2` |
| measurement effect G_C (class decides) | `G1` |
| interaction I = G_C - G_N | `interaction_G1_minus_G2` |
| A_1; A_2; T_curv; T_disp | `A1` (`A1_dispersed_nominal`, `A1_by_size`, `A1_evsi_minus_poisson_evsi`); `A2` (`H9_A2_class_beyond_dispersed_nominal`, `A2_bma_evsi_minus_evsi`); `T_curv` (`H10_T_curvature_only_class`); `T_disp` (`H11_T_dispersion_only_class`) |
| effect of at least 5% of S with an interval below zero (a flag of the older result files; the paper does not use it) | `criterion_met`; `reading`: "meets" (grocery files) |
| worst-decile loss | `cvar`, `worst_decile_mean`, "CVaR" |
| variance-to-mean ratio | `e_variance_to_mean_weeks0_14`; "variance-to-mean ratio" |
| successive-difference index | `dispersion_index` in `real.py`; "dispersion index" |
| dispersion rule | "window estimator": `diff_window`, `W`, conditions `*_hat_w`, `window_W`, `window_estimator_evsi` |
| dispersion rule with product history | "history estimator", "window-plus-history estimator": `diff_history`, `H`, conditions `*_hat_h`, `history_H_secondary` |
| gift retail | `retail` (conditions `retail_*`, `retail_instances.json`); "retail", "retail demand" |
| weekly sales | `stw` (conditions `stw_*`, `stw_instances.json`; `second` in `empirical_quantile_baseline.json`); "second source", "second demand source" |
| grocery | `grocery` (conditions `grocery_*`, `grocery.json`, `grocery_dispersion.json`) |
| M5 | `m5` (conditions `m5_*`, `m5.json`, `m5_instances.json`) |
| decision structure with initial stock and fixed order cost (z, F) | `order_cost_*` (conditions `*_oc_mean_k10_*`, `*_oc_mean_k30_*`, `*_oc_half_k10_*`, `*_oc_half_k30_*`; `initial_stock_rule`, `initial_stock` = x0, `fixed_order_cost` = K) |
| measurement fixed at the last candidate week | `fixed_last_week` (arm `fixed8_bma_act`, conditions `*_ps1_fixed8`) |
| turbofan benchmark | `turbofan` (conditions `turbofan_pc<c>`); "C-MAPSS", "turbofan" |
| synthetic inventory task; synthetic maintenance task | tasks `inventory`, `maintenance` (conditions `inv_*`, `m_*`) |
| recorded data | "public data", "real data" (`public_data`, `real`) |
| synthetic comparison; transition map | `synthetic_comparison_*`; `transition_map` |
| recorded-data comparison | `public_data` ("public-data comparison") |
| crossed comparison | `crossed_arms` ("crossed-arm analysis") |
| class-weight learning | `class_weight_learning` (arms `ep_*`) |
| component analysis; dispersion analysis | `component_analysis`; `dispersion_analysis` |
| dispersion-rule analysis | `estimated_dispersion` ("estimated dispersion") |
| pre-decision cohort | `cohort/`, `pre_decision_cohort_real.json`, `pre_decision_cohort_synthetic.json` |
| windows eligible on pre-decision data | `prelim_crossed`, tasks `retail_prelim`, `stw_prelim` ("windows admitted by the pre-decision eligibility rule") |
| grocery analysis | `grocery`, `grocery_dispersion` (configurations, analysis scripts and result files) |
| distribution-free comparison | `empirical_quantile_baseline`, `quantile_information_curve`, `full_record_orders` |

The subscripts of the paper name what is held fixed: D_N and G_N hold the nominal side fixed, D_C and G_C the class side.
The indices of the package follow the two decomposition paths instead: `D1` and `G1` belong to the path that changes the
decision first (`D1 + G1 = total`), `G2` and `D2` to the path that changes the measurement first (`G2 + D2 = total`).
Hence D_N = `D1`, D_C = `D2`, G_N = `G2` and G_C = `G1` (definitions in `analysis/analyze_crossed_arms.py`).

## Provenance

(a) The synthetic comparison was run with the module in `legacy/acquisition_study_synthetic`. In its tilted-prior
maintenance condition the enlarged-class members use a uniform prior; the module in `src/` (used by all other analyses)
gives them the belief prior instead. With `src/`, the robust-EIG mean of that one row of Table S16 would be 0.541 instead
of 0.576; no other cell of Table S16 changes. `tests/test_synthetic_legacy.py` shows the difference on an archived
instance. The legacy module differs from the one used for the runs only in comments.

(b) All other analyses use `src/`, which differs from the code that produced their archived rows only by additions:
options that some configurations switch on, and the two crossed-arm rows per instance, which `src/` also writes for the
transition-map and public-data configurations. For the first instance of every condition of job 0 of each configuration,
every archived row is reproduced exactly (design, action and regret; `scripts/run_jobs.py --jobs 0 --instances 1`). A full
re-run of job 0 of the crossed-arm configuration gives the archived 2,200 rows with every field equal; the only difference
is the field `target` (the realized demand), which `src/` adds to every demand-task row, so the file is not byte-identical.

(c) In the transition-map configuration the real-data tasks evaluate the same first block of instances in every job; those
rows are not used. The public-data comparison (Fig. S1, Fig. S2 and Tables S3 and S4) comes from the public-data configuration, and
`results/transition_map.json` holds only the synthetic map (`--synthetic-only`).

(d) The estimated-dispersion analysis uses 90 validated jobs: 82 original jobs and 8 re-executed jobs whose original
source-integrity checks failed. The assembly report records equality of the original and re-executed rows for all eight
pairs (`results/estimated_dispersion_job_assembly.json`).

(e) The 50 excluded retail windows were selected on the target week: the eligibility rule uses weeks 0 to 14 only
(`data/processed/retail_instances.json`, field `rule`), and windows whose week-15 target exceeds the action set are kept
separately in `retail_gt200_instances.json`.

(f) Descriptive summaries computed from the rows of other configurations, without runs of their own: the crossed-arm 2x2
factorial view (`analysis/crossed_arms_factorial.py`, Table S6), the order quantities on the second source
(`analysis/dispersion_order_quantities.py`), the window-weighted calendar figures (`analysis/calendar_window_weighted.py`,
Section B.6), the distribution-free order (`analysis/empirical_quantile_baseline.py`, `analysis/quantile_information_curve.py`
and `analysis/full_record_orders.py`; Part C) and the five files of `analysis/fills_from_rows.py`,
`analysis/class_none_sources.py`, `analysis/weekly_start_weeks.py`, `analysis/grocery_pair_rule.py` and
`analysis/grocery_count_tails.py` (table of outputs above). `analysis/curvature_grid_sensitivity.py` re-evaluates 58
windows for the grid sensitivity of Section B.3. The reading rules of Table S11 (`analysis/analyze_target_quantile.py`),
Table S15 (`analysis/analyze_prelim_crossed.py`) and the grocery analysis of Section C.1 (`analysis/analyze_grocery.py`) are
implemented in those scripts; the cost-ratio sensitivity (`analysis/cost_ratio_sensitivity.py`, Table S22) reports effects
without reading rules.

## Determinism

All random streams of the experiments are keyed by `SeedSequence([VERSION, TASK_ID, instance, STREAM])` in `design.py`,
so the truth, the initial data and every potential measurement outcome are the same across methods and beliefs. Jobs are
numbered in seed order, and the bootstrap intervals of the analyses depend on the order of the rows, so keep the job
order when re-running. All computation is single-threaded on CPU.

Numerical conventions of the design choice: the arms implemented in `src/acquisition_study/` score the candidate designs on
a finite outcome grid and take the first minimiser (`np.argmin`, i.e. the earliest candidate time on exact ties); there is
no tie tolerance. The pre-decision cohort and the calendar sensitivity use instead the bounded selection rule of
`cohort/src/cohort_analysis/model.py`: the count grid is extended until the truncation bound of every belief is at most
max(1e-8, 1e-6 rho) (reaching the 20,000 cap first is a numerical failure), the tolerance is max(1e-8, 1e-10 rho), a
design that wins by more than its truncation bound and the tolerance is taken when one exists, and otherwise the latest
candidate within the bounds. For the core demand tasks the count grid of a condition runs from 0 to the largest
1 - 1e-10 posterior-predictive quantile over the primary belief and the enlarged-class members of that condition, capped at 20,000 (`real.py`). The same nominal belief can
therefore be scored on different grids in conditions with different classes, and where its value of measurement is
numerically zero the chosen design can change with the grid. `analysis/curvature_grid_sensitivity.py` quantifies this for
the curvature-only class on the 58 windows with near-zero acquisition value; `analysis/curvature_common_grid_run.py` and
`analysis/curvature_common_grid_analyze.py` recompute the curvature-only condition for all 4,489 windows on the full-class
grid (summary in `results/curvature_common_grid.json`: the nominal reference matches the crossed-arm rows in every window and
H10 is -2.2% of S0, 98.75% interval [-3.6, -0.8]%). The per-window rows of that run (about 27 MB) are not included.

API note: `robust_scores` in `cohort/frozen_core/design_core.py` returns three values, the minimum EIG over the models, the
maximum over the models of the expected loss of the common BMA action rule, and the BMA expected posterior risk; its
docstring names only the first two. The file is kept byte-identical because its SHA-256 is part of the cohort's recorded provenance.

## License and data

Code: MIT License (`LICENSE`). Data: see `DATA_NOTICE.md` for the sources, terms of use and changes of the processed data;
the NASA C-MAPSS data and the engine instances derived from them are not redistributed, and neither are the Hierarchical
Sales Data (grocery source), the M5 competition data, their windows and their per-window rows.
