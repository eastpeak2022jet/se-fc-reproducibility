# SE-FC methods and ABIDE reproduction code

This package contains the ABIDE analysis and the shared SE-FC, logistic regression (LR) and multilayer perceptron (MLP) implementations. The ABIDE analysis uses 435 archived functional-connectivity matrices to predict autism spectrum disorder versus control under leave-one-site-out evaluation.

## Install and try the synthetic example

Run commands from the directory containing this README. Release verification used 64-bit Python 3.13.11 on Windows, an Intel Core i5-12500H and CPU PyTorch 2.9.1. Use a fresh virtual environment with that Python version. For a CPU installation:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install -r requirements.txt
python -B tests/smoke.py
```

The test generates 96 synthetic records across four sites. It prepares local metadata, fits five model configurations on two seeds, and runs the analyses, including network summaries. Its small grids, short schedules and reduced resampling counts are for interface verification. To retain its outputs, use `python -B tests/smoke.py --work ../work/synthetic` with a new directory. The test runs on CPU.

## Obtain the inputs

For access to the ABIDE connectivity archive, request the derived matrices with their row order and site labels under the applicable data agreements. Re-extraction may change the correlations even when participant identities match. The [ABIDE Preprocessed Connectomes Project](https://preprocessed-connectomes-project.org/abide/download.html) is a public source of processed ABIDE time series, but it does not supply this exact archived matrix file.

The study also used resting-state fMRI from the SRPBS OPEN cohort to study major depressive disorder and healthy controls. The data source is the [DecNef Project Brain Data Repository](https://bicr-resource.atr.jp/srpbsopen/).

| Cohort | Required NumPy archive fields | Transformation and covariates |
|---|---|---|
| ABIDE | `x` with shape (records, 116, 116), binary `y`, and aligned `SITE_ID` | Read the strictly upper triangle of the symmetric archived matrices in NumPy row order, retaining the stored scale. For the local covariate file, supply `AGE_AT_SCAN`, `SEX` (1 male, 2 female) and `func_mean_fd` in mm. |

Labels in the modelling files use 1 for the case group and 0 for controls. The primary ABIDE file contains connectivity values and cannot identify its upstream time-series preprocessing from those values alone. All programs below create private working files. In particular, split files, score files, metadata and checkpoints belong under a separate local working directory. Only use `--trusted-objects` for NumPy archives obtained from a trusted source.

## Rebuild folds, fit models and evaluate

```sh
python -m preparation.cohorts --dataset ABIDE --input ../inputs/abide.npz --out ../work/abide.npz --metadata-out ../work/abide_meta.csv --trusted-objects
python -m preparation.folds --dataset ABIDE --data ../work/abide.npz --out ../work/folds --verify
python -m training.run --dataset ABIDE --data ../work/abide.npz --folds ../work/folds --out ../work/fits --device cpu
python -m evaluation.run all --dataset ABIDE --cohort ../work/abide.npz --fits ../work/fits --metadata ../work/abide_meta.csv --atlas-map ../work/roi_network.csv --out ../work/report_abide
```

To generate the bilateral AAL-to-Yeo mapping used above, supply the matching atlas images and ordered labels.

```sh
python -m evaluation.atlas_map --aal ../inputs/aal.nii.gz --labels ../inputs/aal_labels.csv --yeo ../inputs/yeo7_liberal.nii.gz --out ../work/roi_network.csv
```

The evaluation command also works without the atlas argument, in which case it returns numeric edge identifiers and omits the optional network summaries. An atlas name alone cannot establish the anatomical column order in a derived archive.

Each fold withholds one entire site for testing. Its validation subset comes from the remaining sites. The primary analysis uses training-only standardization and the source reference. The configuration contains the ten ABIDE seeds, search grids and stopping rules. The split checksum list covers 100 individual ABIDE folds and ten complete seed bundles. The verification step checks the regenerated files byte for byte. Training resumes from receipts for completed fits. Use separate output directories for changes of settings or device.

On a CUDA-enabled installation, replacing `--device cpu` by `--device cuda` selects the GPU for the two Hybrid training paths. The primary shape, LR and MLP paths run on CPU as in their corresponding main study jobs. Historical software versions varied. The original ABIDE jobs used Python 3.8.10, NumPy 1.24.2, scikit-learn 1.3.2 and PyTorch 2.0.0 with CUDA 11.8 on the RTX 4090 Hybrid jobs. SciPy 1.10.1 was recorded for the ABIDE CPU jobs. The original CPU model was unrecorded. The ABIDE Hybrid replacement fits used Python 3.9.25 and PyTorch 1.13.1 with CUDA 11.6 on an RTX 3050 Ti Laptop GPU. A new fit may select a different checkpoint across hardware or runtime versions.

## Reproduce the ABIDE portions of the manuscript tables

In the table, a single analysis name replaces `all` in the corresponding full evaluation command above. Keep its dataset, cohort, fits, and metadata arguments. Write each diagnostic to its own output directory when using different settings.

| Manuscript item | Command or analysis name | Where to look |
|---|---|---|
| Table 1, retained ABIDE cohort | `python -m preparation.describe --cohort ../work/abide.npz` | Counts by site and label and totals. |
| Table 2, Hybrid architecture | `python -m preparation.describe --architecture` | Architecture and dropout configuration. Model construction is in `models/hybrid/`. Figures 1 and 2 are conceptual diagrams. |
| Table 3 and Figure 3, reproducibility | `stability` | `stability.csv` for the single-seed, fixed-site, fixed-seed and split-half comparisons. |
| Table 4 and Figure 4, ABIDE candidate connections | `candidates` with the atlas map | `raw_direction_screen.csv` and `candidates.csv`. Candidate importance averages absolute evidence within each fit before averaging over sites and seeds. The standalone LR rank uses seed-averaged signed contributions. |
| Table 5 and Figure 5, predictive performance | `performance` | `main_performance.csv`, `paired_auc.csv`, `site_auc.csv`. Use the seed-average estimate for the main table. The distinct margin-ensemble estimate is in `ensemble_summary.csv`. |
| Table 6 and Figure 6, Hybrid explanation pathway | `hybrid` | `hybrid_summary.csv`, `hybrid_comparisons.csv`, `hybrid_selected_epochs.csv`, `hybrid_epoch_curves.csv`. This includes the same-checkpoint correction-off control and the separately trained backbone-only control. |
| Table 7 and Figure 7, components and controls | `components` and `demographics` | `components_summary.csv`, `coefficient_permutations.csv`, the demographic-control summary and `component_correlations_by_site.csv`. |
| Table A.1, classification metrics | `performance` | `main_performance.csv` and `per_seed.csv` contain accuracy, balanced accuracy, sensitivity and specificity. |
| Table A.2 and ABIDE motion sensitivity | `demographics` and, on ABIDE, `motion` | `demographics.csv`, `demographic_group_tests.csv` and `motion_*.csv`. Each adjusted regression uses one observation per participant. |
| Table A.3, held-out-site AUC | `performance` | `site_auc.csv` gives the per-site AUC values used in the equal-site summary. |
| Section 4.1, completeness, perturbation and matrix validity | `exactness`, `psd`, and on ABIDE `aopc` | `exactness.csv`, `psd.csv`, `aopc_summary.csv`. Reproducing the original three-seed AOPC requires the original selected checkpoints and the historical row identifier convention. The PSD diagnostic uses its own ranking and reference. |
| ABIDE model-family selection counts | `components` | Count the `family` column of `components_folds.csv` across all configured folds. Each shape fit also records this value under `metrics.overall_family` in `record.json`. |
| Figure S2, edge response curves | `candidates` | `candidate_deviation_curves.csv` uses a standardized deviation grid. |

For full output definitions, grouping conventions, and the two rankings used in the candidate analysis, see [evaluation instructions](evaluation/README.md). The model configuration is in [study.json](configs/study.json) and the reference split hashes are in [folds.csv](checksums/folds.csv).
