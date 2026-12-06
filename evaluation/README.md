# Evaluating saved leave-one-site-out fits

Run these commands from the repository root. Supply a prepared cohort and the output of `training.run` for that exact file. The evaluator checks cohort and fold-file SHA-256 receipts, the held-out rows and the partitions. Write outputs to a fresh local directory per cohort and run.

```sh
python -m evaluation.run performance --dataset ABIDE --cohort /local/abide.npz --fits /local/fits --out /local/performance
python -m evaluation.run all --dataset ABIDE --cohort /local/abide.npz --fits /local/fits --metadata /local/abide_meta.csv --atlas-map /local/roi_network.csv --out /local/abide_analysis
```

The ordered seeds are in `configs/study.json`. The defaults are Top-30, 2,000 bootstrap samples and 100 coefficient permutations. `--seeds`, `--top-k`, `--replicates` and `--permutations` permit smaller diagnostic runs. Split-half comparisons require an even number of distinct seeds. The post-fit global control requires at least three source-training sites and both classes at each site.

For demographic, motion and adjusted-score analyses, supply one local CSV row per cohort record, with `row` (zero-based), `age`, `male` (0 or 1) and `mean_fd` (mm, blank when unavailable). Optional `site` and `label` columns are checked against the cohort. ABIDE historical AOPC also requires `subject_id` in its original string representation because the random-order generator used that string. Keep metadata, fit files and derived outputs outside the source repository.

| Analysis | Primary outputs and definition |
|---|---|
| `performance` | `site_auc.csv`, `per_seed.csv`, `main_performance.csv`, `paired_auc.csv`. Compute AUC within each held-out site, equally weight sites within seed, then summarize seeds. Sensitivity, specificity and accuracy use positive margin ≥0. For paired uncertainty, bootstrap participants within site and class, using identical draws across models and seeds. Wilcoxon uses paired seed-mean differences across sites, with exact sign enumeration and a six-contrast Holm family. `ensemble_sites.csv` and `ensemble_summary.csv` score mean margins across seeds before computing AUC. |
| `stability` | `stability.csv` reports overlap and Jaccard across seeds, first versus second seed half, seeds at fixed site, and sites at fixed seed. `between_model_stability.csv` compares the complete signed-evidence ensembles. At equal importance the lower zero-based edge index ranks first. With a network map, `network_half_contrasts.csv` and `network_half_agreement.csv` give signed case–control contrasts and Spearman agreement. |
| `ranking-controls` | `alternative_rankings.csv` compares four site lists at fixed seed: mean absolute held-out evidence, mean absolute evidence for the same entire cohort scored with each fit, absolute held-out case–control evidence difference and absolute raw FC Cohen's d. Common-cohort scoring is a descriptive ranking diagnostic and includes source-training records. |
| `candidates` | `raw_direction_screen.csv` and `raw_direction_count.csv` apply the pooled raw FC sign screen. For retained ABIDE edges, `candidates.csv` includes case–control contrasts, seed hits, both LR ranks, earlier joint-screen membership, departures and slope agreement. `candidate_deviation_curves.csv` supplies the site-level S2 curves. Candidate-specific curves need a nonempty shared range. A run with no passing edges produces the screen/count and omits the curve files. |
| `components` | `components_folds.csv`, `components_sites.csv` and `components_summary.csv` give full, fitted linear component, nonlinear component, same-program LR, and a separate grouped-validated six-feature global LR. `coefficient_permutations.csv` permutes entire nonlinear coefficient vectors across edges while fixing each fit's bases and linear part. A separate mean-coefficient calculation replaces all vectors by their across-edge mean. `component_correlations_by_site.csv` and `ensemble_deviation_correlations.csv` give per-site correlations before and after score averaging. |
| `exactness` | `exactness.csv` compares the saved held-out margin with the intercept plus summed contributions and an independent forward replay. The deletion identity compares the margin change on replacing random edges by reference against their original summed contributions at subset sizes 1, 30, 67 and 334, eight repetitions per size. |
| `hybrid` | `hybrid_summary.csv`, `hybrid_comparisons.csv`, `hybrid_selected_epochs.csv` and `hybrid_epoch_curves.csv`. Compare the complete model, the same fitted backbone with its correction switched off, and the backbone retrained with the explanation head removed. The epoch mean uses only fits with observations at that epoch. |
| `psd` | `psd.csv` reports minimum-eigenvalue summaries and the fraction below −10⁻⁶ by perturbation, amount and scale, using the first configured seed. ABIDE reports both treating the archived values as correlations and applying inverse Fisher transformation. |
| `aopc` | `aopc_folds.csv`, `aopc_by_seed.csv`, `aopc_summary.csv` score zero-replacement deletion and insertion in the original predicted class for the historical ABIDE design. Default ABIDE AOPC uses the first three seeds (54, 113, 115). Explicit `--seeds` overrides this. Reproducing the original values requires the corresponding original fitted predictors as well as the subject strings. |
| `motion` | `motion_counts.csv`, `motion_site_correlations.csv`, `motion_adjusted.csv`, `motion_sensitivity.csv`. Reuse saved ABIDE scores for all records, available FD and FD ≤0.2 mm. Report single-seed and ensemble AUC separately. The adjusted association uses one seed-averaged score per participant plus age, sex, FD and site. |
| `demographics` | `demographics.csv`, `demographic_group_tests.csv` and the demographic control folds/summary. Compute per-site group counts, descriptive statistics, group tests and LOSO covariate-only classifiers. |
| `all` | Runs the ABIDE analyses, including historical-design AOPC. `candidates` already writes the stability outputs. |

## Candidate rank and signed ensemble rank

Let `e(i,s,r,j)` be held-out participant i's signed contribution from edge j, for site s and seed r. For the direction-replication screen, first average `abs(e)` over the participants within each fit, then equally across held-out sites and seeds. The Top-30 is taken from these per-fit absolute values. Retain edges whose raw case–control difference has the pooled sign in at least eight of ten ABIDE sites.

For ensemble prediction and evidence, first average the signed quantities over seeds for each participant. The ranking is the equal-site average of the mean absolute values of those participant-level ensemble contributions. Both the LR rank column and the earlier joint-screen starting list use this signed-ensemble ranking. The earlier screen required raw and contribution differences to share the same positive or negative sign in the required number of sites, with a zero tolerance of 10⁻¹². The later screen tests the sign of raw FC against the pooled raw difference. These orderings can yield different results through signed cancellation.

## Numerical definitions for the figures

- For Table 4, align each edge's curves at the same 101 raw FC values, then transform each value separately with that fit's source mean, standard deviation, clipping and reference. For S2, evaluate every fit at the same 101 standardized deviation values. For each coordinate system, intersect the sites' 5th–95th percentile intervals; in S2 each site's deviations pool its held-out observations across seeds. Average the fitted curves over seeds within site, subtract the least-squares line, and express the residual range as a percentage of the curve's range. The table gives the median across sites.
- To examine how averaging affects the association, compute a within-site nonlinear-score versus mean-absolute-deviation Spearman correlation separately per seed and then take the mean of defined correlations. For the ensemble correlation, average both quantities over seeds per participant first, then compute one Spearman correlation per site. The two values are reported together in `ensemble_deviation_correlations.csv`, as `mean_of_seed_rho` and `rho`, respectively.
- The PSD check and the original AOPC differ in ranking and replacement. PSD ranks Hybrid evidence by signed agreement with the predicted class and uses a clipped source-training mean as the Hybrid baseline. AOPC ranks absolute edge evidence, replaces edges by zero on the archive scale before the fold transformation, and fixes the original predicted class for all seven perturbation levels. Its ten random permutations per participant are averaged before participant-weighted aggregation per seed. The PSD summaries describe the matrices constructed for that diagnostic.

## Optional network mapping

Provide a CSV with the ordered `roi_index_0based` and `final_group` fields, optionally `aal_name`. To regenerate the bilateral AAL-to-Yeo map, install `nibabel` and supply the matching local PCP AAL atlas and its numeric ID-to-name CSV, plus the Yeo 2011 seven-network liberal atlas:

```sh
python -m evaluation.atlas_map --aal /local/aal.nii.gz --labels /local/aal_labels.csv --yeo /local/yeo7_liberal.nii.gz --out /local/roi_network.csv
```

The map uses nearest-neighbour voxel labels, bilateral pooling for paired AAL regions, a 20% cortical coverage threshold, and anatomical subcortical/cerebellar assignments. The network contrast for each unordered pair is the mean signed case–control difference across its edges. Supplying a map specifies an assumed ROI order; the program cannot establish the input archive's anatomical column order.

## Scope of reproduction

These commands report numerical tables. Reproducing historical estimates depends on the cohort, source-reference fits, selected checkpoints and ordered seed list. A fresh fit evaluates the implementation in its current environment. It can differ from an archived model trained on different hardware. The original ABIDE Hybrid histories used recovered and replayed fits; regenerated histories describe the newly trained models. A numerical PSD diagnostic or an internally replicated edge does not by itself establish physiological validity or external replication.
