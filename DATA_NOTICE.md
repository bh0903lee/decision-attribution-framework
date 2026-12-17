# Data notice

This package contains processed instances of the two UCI datasets and analysis outputs derived from six public
datasets. The raw files are not redistributed, nor are the processed C-MAPSS instances and the windows of the grocery
and M5 sources (see below). To rebuild the processed instances, download the raw files yourself (links below), place them as
described in `scripts/prepare_real_data.py`, and run `python scripts/prepare_real_data.py --raw-dir RAW --out OUT`; the
grocery and M5 sources have their own scripts (see their sections). The SHA-256 of every raw file used is recorded below and in the
`raw_sha256` field of each processed file.

## UCI Online Retail II

- Source: D. Chen, *Online Retail II*, UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D,
  https://archive.ics.uci.edu/dataset/502/online+retail+ii.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.
- Raw file: `online_retail_II.xlsx`, SHA-256 `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.
- Changes made: invoice lines were filtered (positive quantities, no cancellations, product codes only), aggregated to
  weekly quantities per product code, cut into non-overlapping 16-week windows and filtered by the eligibility rules in
  `scripts/prepare_real_data.py`; the windows of `retail_prelim_instances.json` were selected by the pre-decision eligibility
  rule in `scripts/prepare_prelim_windows.py`. No customer identifiers, invoice numbers, prices or countries are kept.
- Files in this package derived from it: `data/processed/retail_instances.json`, `data/processed/retail_gt200_instances.json`,
  `data/processed/retail_prelim_instances.json`,
  `results/calendar_sensitivity/evaluated.jsonl`, `results/calendar_sensitivity/panel_manifest.json`, the per-window losses
  in `results/headline_rows.json.gz`, and the aggregated results in `results/`.

## UCI Sales Transactions Dataset Weekly

- Source: J. Tan (2014), *Sales Transactions Weekly*, UCI Machine Learning Repository, https://doi.org/10.24432/C5XS4Q,
  https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
- Raw file: `Sales_Transactions_Dataset_Weekly.csv`, SHA-256 `6f939a928c04820bc291a6184f4f1d0be694b8de58d949e808852804f25969c3`.
- Changes made: the weekly purchase quantities (columns W0..W51) were cut into 16-week windows starting at weeks 0, 16 and
  32 and filtered by the same eligibility rule as the retail windows (`stw_prelim_instances.json`: by the pre-decision
  eligibility rule, as the retail windows of `retail_prelim_instances.json`).
- Files in this package derived from it: `data/processed/stw_instances.json`, `data/processed/stw_prelim_instances.json`, the per-window losses in
  `results/headline_rows.json.gz`, and the aggregated results in `results/`.

## NASA C-MAPSS turbofan engine degradation simulation data

- Source: *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center;
  described in A. Saxena, K. Goebel, D. Simon and N. Eklund (2008), Damage propagation modeling for aircraft engine
  run-to-failure simulation, 2008 International Conference on Prognostics and Health Management (PHM), IEEE,
  https://doi.org/10.1109/PHM.2008.4711414.
- Download: NASA Prognostics Center of Excellence data repository (data set 6, "Turbofan Engine Degradation Simulation");
  the archive used here was obtained from
  https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip.
- Raw file: the downloaded archive (stored as `cmapss/cmapss.zip`), SHA-256
  `c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2`; the text files of its inner `CMAPSSData.zip` are
  extracted to `cmapss/CMAPSSData/`. The raw files are not redistributed.
- Changes made: a health index (mean of two z-scored sensors, affinely calibrated on FD001-train), its values at the
  observation and candidate measurement cycles, and the failure cycle and horizon-failure label of each engine of
  FD003-train, FD001-test and FD003-test. Rules in `scripts/prepare_real_data.py`.
- Terms of use: the NASA data catalogue lists the license of this dataset as not specified, and the readme of the archive
  states no license terms. Obtain the raw files from NASA and follow the terms published there; this package grants no
  license for them or for data derived record by record from them.
- Not included: the processed engine instances `data/processed/turbofan_instances.json` (health-index values, failure
  cycles and labels per engine). Generate them locally from the downloaded archive (about a second):

      python scripts/prepare_real_data.py --raw-dir RAW --out OUT --only turbofan
      cp OUT/turbofan_instances.json data/processed/

  The file read by the archived runs has SHA-256 `94d896448494f965874bf81b7b7029c3f0aa1e764661ba8b9fc34fc905efb2da`.
  With the pinned packages the script writes a file (SHA-256 `91b6cfcbd664ce36b5ca8a65144fca85c434ff6dda4ed143ea9271f4b8c7ae7a`)
  with the same engines, failure cycles, labels and losses, whose floating-point values differ from that input by less
  than 1e-12 relative. Evaluating the C-MAPSS conditions of `configs/public_data.json` on either file gives the same regret in all
  15,048 rows; the maximin-EVSI arm selects a different measurement time in 248 of them, where candidate scores tie to
  rounding, and stored scores and risks can differ at rounding level. The `license` field of the file is a label written by the script, kept unchanged for comparability with the
  archived input; it is not a license statement (see Terms of use above). The C-MAPSS conditions of the experiments and the turbofan analyses need this
  file. Without it, two tests of `tests/test_core.py` are skipped and the C-MAPSS part of a third is omitted; the value
  checks do not use it.
- Files in this package derived from it: the aggregated results in `results/`.

## Hierarchical Sales Data (grocery source)

- Source: P. Mancuso, V. Piccialli and A. M. Sudoso, *Data for: A machine learning approach for forecasting hierarchical
  time series*, Mendeley Data, V1, https://doi.org/10.17632/njdkntcpc9.1; also listed in the UCI Machine Learning
  Repository as *Hierarchical Sales Data*, https://archive.ics.uci.edu/dataset/611/hierarchical+sales+data. The data were
  introduced in Expert Systems with Applications 182 (2021) 115102, https://doi.org/10.1016/j.eswa.2021.115102. They hold
  118 daily series of units sold (four brands) at an Italian grocery retailer, 2014-01-02 to 2018-12-31, with promotion
  flags.
- Terms of use: the two listings state different licenses. The Mendeley Data record states "CC BY NC 3.0" ("You are free
  to adapt, copy or redistribute the material, providing you attribute appropriately and do not use the material for
  commercial purposes"). The UCI page states "This dataset is licensed under a Creative Commons Attribution 4.0
  International (CC BY 4.0) license". This package assumes the stricter statement (CC BY-NC 3.0), and because the code of
  the package is under the MIT License, which permits commercial use, neither the raw file nor anything that reproduces
  it window by window is redistributed. Obtain the file from the source and follow the terms published there.
- Raw file: `hierarchical_sales_data.csv`, SHA-256 `0dfd4a5bf801bf79ddb5fb1f6bc8d023487c36dd6a2a70b312cdfa9fa6568d83`.
  `scripts/fetch_grocery_data.sh` downloads it from the public file interface of Mendeley Data (no login) and checks the
  hash.
- Changes made: daily units are summed over complete Monday-start weeks (week 0 = 2014-01-06; 260 weeks; the 27 days
  absent from the file count as zero), cut into non-overlapping 16-week windows starting at weeks 0, 16, ..., 240 and
  filtered by the eligibility rule of the retail windows (at least 12 positive weeks and a maximum of at most 200 in weeks
  0 to 14; windows whose target exceeds 200 are dropped). The promotion flags are not used. Rules in
  `scripts/prepare_grocery_windows.py`.
- Not included: the windows `data/processed/grocery_instances.json` (weekly quantities per product and window), the
  per-window rows of the two grocery configurations, and any per-window quantity, order or loss of this source. Build the
  windows locally (seconds):

      bash scripts/fetch_grocery_data.sh RAW/hierarchical_sales_data
      python scripts/prepare_grocery_windows.py --raw-dir RAW --out OUT
      cp OUT/grocery_instances.json data/processed/

  The script writes 1,722 windows of 117 products (3 windows dropped for a target above 200); the file has SHA-256
  `d62dd93476afd46a8e481df4eab9763b4dcf36e04fcce27a84870d7bfbc05f6f`. The `license` and `source` fields of the file are
  labels written by the script. The grocery configurations and the three analyses that read the grocery windows need this
  file; the tests and the value checks do not.
- Files in this package derived from it: aggregated results only (`results/grocery.json`,
  `results/grocery_dispersion.json` and the grocery entries of `results/quantile_information_curve.json`,
  `results/full_record_orders.json` and the other result files of the grocery configurations, and of
  `results/daf_reports.json`, `results/stability.json` and `results/audit_deploy.json`): readings, means, medians, worst-decile means, bootstrap intervals, shares and counts over all
  1,722 windows or over groups of at least 102 windows.

## M5 Forecasting - Accuracy (M5 source)

- Source: the competition data of *M5 Forecasting - Accuracy* (Kaggle, 2020; data by Walmart), described in S. Makridakis,
  E. Spiliotis and V. Assimakopoulos (2022), M5 accuracy competition: Results, findings, and conclusions, International
  Journal of Forecasting 38(4), 1346-1364, https://doi.org/10.1016/j.ijforecast.2021.11.013. Daily unit sales of 3,049
  products in each of ten Walmart stores, 2011-01-29 to 2016-05-22.
- Terms of use: the competition rules (section "Competition Data") allow access and use of the competition data for
  non-commercial purposes, including academic research and education, and do not allow redistributing them or making them
  available to anyone who has not accepted the rules. Download the files from the competition page on Kaggle after
  accepting the rules. Neither the raw files nor anything that reproduces them window by window is part of this package.
- Raw files read: `sales_train_evaluation.csv`, SHA-256 `4b4a47c44c38380d2a9168216fea8c9ff2f31b1ddb772f8a0995952a038b8aa0`,
  and `calendar.csv`, SHA-256 `d12b5914ef03e66649adf5dd9e996e6602251c22b7a6af8f1f7e3aa12f8860f5` (checked by the script).
- Changes made: store CA_1 (and, for Section D.3 of the Supplementary Material, stores TX_1 and WI_1) and the items whose
  SHA-256 hash of the item identifier, read as an integer, is 0 modulo 10 (338 items per store); daily units summed over complete Walmart weeks (Saturday to Friday, week 0 = 2011-01-29, 277 weeks); cut
  into non-overlapping 16-week windows starting at weeks 0, 16, ..., 256 and filtered by the eligibility rule of the other
  demand sources (windows whose target exceeds 200 are dropped). Prices, events and SNAP columns are not used. Rules in
  `scripts/prepare_m5_windows.py`.
- Not included: the windows `data/processed/m5_instances.json`, the per-window rows of the M5 configurations and any
  per-window quantity, order or loss of this source. Build the windows locally (about 30 seconds):

      python scripts/prepare_m5_windows.py --raw-dir RAW/m5 --out OUT
      cp OUT/m5_instances.json data/processed/

  The script writes 3,029 windows of 325 products (2 windows dropped for a target above 200); the file has SHA-256
  `f74e48c7ac5acd4165a04023302ebe2fe07697bb2df14bb6009cd9635b2dbb29`. With `--store TX_1` it writes 2,696 windows of 309
  products (2 dropped; SHA-256 `892a5c25738510e43d21588b922ed353116d8ba3853dcae2225c0df5c2de588d`) and with `--store WI_1`
  2,764 windows of 321 products (none dropped; SHA-256 `49de1001566dc1203db1c1157d97982cfee5abf27ec5552d7c508e008c3f12b7`).
  Its `source` and `license` fields are labels written by the script. `run.py --stage verify` ignores the file.
- Files in this package derived from it: aggregated results only (`results/m5.json`, `results/m5_stores.json`, `results/m5_stores_cost_ratio.json` and the M5
  entries of `results/daf_reports.json`, `results/stability.json` and `results/audit_deploy.json`): means, medians,
  worst-decile means, bootstrap intervals, shares, counts and readings over all windows of a store or over its pooled
  deployment windows; the configurations `m5_TX_1.json`, `m5_WI_1.json` and
  `m5_fixed_last_week.json` contain no data.

## Gas Sensor Array Drift at Different Concentrations (gas-sensor array)

- Source: A. Vergara, *Gas Sensor Array Drift at Different Concentrations*, UCI Machine Learning Repository,
  https://doi.org/10.24432/C5MK6M, https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations;
  described in I. Rodriguez-Lujan, J. Fonollosa, A. Vergara, M. Homer and R. Huerta (2014), On the calibration of sensor
  arrays for pattern recognition using the minimal number of experiments, Chemometrics and Intelligent Laboratory Systems
  130, 123-134. 13,910 exposures of 16 metal-oxide sensors to six gases in ten time-ordered batches.
- License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
- Raw file: the downloaded archive `gas270.zip` (files `batch1.dat` to `batch10.dat`), SHA-256
  `98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e`. `scripts/fetch_gas_data.sh` downloads it from the UCI
  repository and checks the hash; `gas/build.py` checks it again.
- Changes made: none to the data; `gas/build.py` parses the 128 features, the gas label, the concentration and the batch
  of every exposure into a local file, and the models use signed logarithms of the features. Batch identifiers and
  concentrations are never model inputs.
- Not included: the raw archive, the parsed file and the per-exposure losses written by `gas/run.py` (they regenerate in
  about a minute, section Gas-sensor array of `README.md`).
- Files in this package derived from it: `results/gas.json` (mean losses, error rates, bootstrap intervals, readings and
  model choices per batch).

## Source field of the processed files

The `source` field of `retail_instances.json`, `retail_gt200_instances.json` and `stw_instances.json` is a label written by
`scripts/prepare_real_data.py` ("Chen, 2019" and "Tan & San Lau, 2014"); `scripts/prepare_prelim_windows.py` writes the same
labels into `retail_prelim_instances.json` and `stw_prelim_instances.json`. It is not the dataset citation; cite the datasets
as given above (D. Chen, 2012, https://doi.org/10.24432/C5CG6D; J. Tan, 2014, https://doi.org/10.24432/C5XS4Q). The label
is left unchanged because the run manifests of the per-instance rows record the SHA-256 of these files.

## Not included

- Raw data files and third-party documents.
- Per-instance experiment rows (`rows.json` per job, about 2.5 GB uncompressed). They regenerate from the
  configurations and seeds, exactly except for the C-MAPSS rows when the engine instances are generated locally (identical
  regrets; some near-tied measurement choices and scores differ, see above). They can be obtained through the journal
  editor during review; see "Per-instance rows" in `README.md`.
- The windows and the per-window rows of the grocery and the M5 sources (see their sections above). The rows regenerate from the two
  grocery configurations once the windows are built locally; they are not part of the per-instance row archive either.
