# Study replication notes

## National reassessment test

The national analysis compares predictions for the next reassessment across local authorities. The data in this release support reproduction of the reported estimates and figures on a laptop. A fresh record-level fit requires the official input archive, a working directory for dwelling-level linkage and ratings, and the fitting environment.

The national archive used for the study contains 19 yearly domestic certificate files. Its size was 8,317,784,039 bytes and its SHA-256 was `66e0f37f665b070d1ebc9326f0e2304e75829a0bfdbd7ca5b2d9337b2c058494`. The archive date is 1 November 2026. A later download can differ. Use the government service for the individual records. [Official data service](https://get-energy-performance-data.communities.gov.uk/)

The national CLI exposes the split, linkage, preparation, local fitting, shared fitting and export stages. The evaluation CLI accepts an independent study directory. Its paired bootstrap reranks the resampled homes within each authority and applies the same capacity to each strategy. For the historical study the analysis set, predictions and outcomes were fixed. Estimates and intervals in this release come from that evaluation. [National protocol](superpowers/specs/2026-11-21-paper4-national-census-registration.md) · [Execution record](superpowers/specs/2026-11-21-paper4-national-execution.md)

```shell
python scripts/paper4_national.py --help
python scripts/run_paper4_national_evaluation.py --help
```

## Own, borrowed and shared models

The [23 December protocol](superpowers/specs/2026-12-23-paper4-national-own-borrowed-shared-registration.md) specifies the additional analyses after the national outcomes had been examined. N1–N3 remain the registered national tests. S1–S3 were fixed before fitting the new models. The [execution record](superpowers/specs/2026-12-23-paper4-national-supplement-execution.md) describes what was known at the time, the timing probe, the repeated fits for three folds and the checks made before evaluation. Forecasts from 752 additional fits were frozen at 11:21 UTC on 25 December 2026, then evaluated using the national resampling scheme.

### Public reproduction

Run `python scripts/reproduce_results.py` for the national comparisons. The script uses aggregate counts from the same test homes where available. For the pooled model excluding the target’s records and the regional models, it reads published totals. It checks reported intervals against the plotted contrasts. The [data guide](data.md) lists the source files. Figures 4a–c use decile summaries and the distribution across authorities. The release excludes the full donor–target pair table, dwelling-level inputs, outcomes and forecasts.

### Record-level workflow

The following describes a separate reconstruction using authorised original data. The public aggregate files alone cannot regenerate individual rankings, new fits or the bootstrap draws. A fresh run needs the national development frames, partitions, exports and evaluation cache created by the parent study. Keep record-level work in a separate private workspace. The commands below display the interfaces.

```shell
python scripts/paper4_national_supplement.py --help
python scripts/build_paper4_national_supplement.py --help
```

1. Use the cluster entry point `scripts/paper4_national_supplement.py` with `--national` pointing to the national study and `--root` pointing to a separate output directory. Run the `tables` stage as a batch job. Copy the complete generated `tables/` directory, including its manifest, to `outputs/paper4_national_supplement_20261223/tables/` in the evaluation workspace.
2. The evaluation driver expects the national study under `outputs/paper4_national_20261121/` and the rural–urban classes at `outputs/paper4_national_urban_rural_20261207/authority_classes.csv`. The latter matches [the public classification file](../data/supplementary/national_authority_rural_urban.csv). Run the `part-a` stage of `scripts/build_paper4_national_supplement.py` for the original forecasts.
3. In the cluster workspace, run `probe` before fitting. The four array stages and their zero-based task indices are `pooled-without` (0–9), `donors` (0–20), `pool` (0–40) and `regional` (0–9). Each runs CatBoost and Ridge. The [Slurm example](../scripts/paper4_national_supplement.sbatch) takes the code directory, national study directory and stage as arguments. Submit it from the new study directory with a `logs/` folder and the appropriate account and resource settings for the cluster.
4. After all tasks finish, run `export` as a batch job and transfer the generated `exports/` folder privately to `outputs/paper4_national_supplement_20261223/exports/`. Run the evaluation driver’s `freeze` stage before `evaluate`. The evaluation uses 1,000 draws by default. Part A and Part B check the original national results before reporting new comparisons.

The [provenance file](provenance.json) records the original freeze and manifest hashes. The four additional frozen Python files retain the study bytes. The public protocol and execution record omit private details. Their hashes are listed separately from the originals, so a fresh run using the public protocol will produce a different freeze. The public Slurm script omits the project account and accepts `CES_PYTHON` for the interpreter.

## Pilot and six-city comparison

The pilot uses separate extracts for Leeds and Brighton and Hove. Its preparation, fitting and evaluation entry points are `scripts/prepare_paper4_external.py`, `scripts/fit_paper4_external.py` and `scripts/evaluate_paper4_external.py`. [Pilot protocol](superpowers/specs/2026-11-19-paper4-two-authority-external-validation.md)

The [table index](tables.md) follows the current manuscript. The dated protocols preserve the study design and the titles used at registration. The historical script `scripts/build_paper4_urban_decisions.py` also produced earlier analyses of predicted band membership and final fitting time. The current manuscript uses the pilot in Table S11 and ends the supplementary analyses with Table S55.

The six-city analysis uses the historical authority extracts, building-grouped splits and the companion studies' development allocations and confirmation registries. Exact row-level reruns require those inputs. The allocation rules, identities of the six authorities, model arms, tuning grids, hypotheses and bootstrap are described in the dated protocol. [Six-city protocol](superpowers/specs/2026-11-14-paper4-segment-pooling-registration.md)

```shell
python scripts/run_paper4_segment_pooling.py --help
```

The six-city preparation code reads any approved building and excluded-certificate identifiers from a local JSON file named by `SHAPE_PRIVATE_REVIEW`. Its fields are `manchester_postcode`, `manchester_building_core` and `solihull_certificate`. They are the verified local identifiers for the original six-city intake. Only a raw-data reconstruction uses these fields. All public analyses run directly on the aggregates.

## Computing versions

Training ran on King's CREATE CPU nodes with 16 cores per fit. The checked training environment used Python 3.9.21, NumPy 2.0.1, SciPy 1.13.1, pandas 2.2.3, scikit-learn 1.6.1, CatBoost 1.2.10, XGBoost 2.1.4, LightGBM 4.6.0 and PyArrow 20.0.0. The shared modelling utilities also import the dependencies pinned in the root requirements file. BLAS and differences between C++ libraries can affect the numerical results for Ridge and XGBoost across platforms.

`src/` contains the final analysis modules. The eight six-city modules and the national evaluation module in the study freeze can be checked against their recorded digests. The `hpc/six_city/` directory contains the two earlier worker modules and the command-line driver retrieved from CREATE that differ from the final versions. It is an overlay for the cluster-side stages, with paths relative to a checkout. The worker modules preserve their original bytes. The two drivers use configurable environment paths. The batch files in `scripts/` accept `CES_PYTHON` for the interpreter. [Study and code checksums](provenance.json)

To reconstruct the six-city worker environment, copy the two directories under `hpc/six_city/` over `src/` and `scripts/` in a separate checkout, matching their names. Set `SHAPE_CLUSTER_REPO` to the compute-node checkout and `CES_PYTHON` to its Python executable. The final analysis and the public reproductions use the ordinary checkout.

The public copies of the protocols retain the registered methods and dates. The GitHub deposit followed evaluation. The published copies omit private correspondence, the project storage path and key-management details. The subsequent analyses are specified separately. [Within-family AUC](superpowers/specs/2026-11-16-paper4-within-family-auc.md) · [Urban–rural grouping](superpowers/specs/2026-12-07-paper4-national-urban-rural.md) · [List turnover](superpowers/specs/2026-12-10-paper4-review-list-turnover.md)

