# Paper 4 national test, own, borrowed and shared models: execution record

Date: 2026-12-23 to 2026-12-25
Status: Complete. Steps 2 to 6 of [the registration](2026-12-23-paper4-national-own-borrowed-shared-registration.md) §9 are done: code and tests, Part A, the timing probe, the fits and the export on CREATE, the freeze, the evaluation and the report. The three statements S1 to S3 are supported. Every result is a subsequent analysis, computed after the later ratings had been read. The manuscript revision of step 7 is a separate decision of the author.

The author approved the registration on 2026-12-23 with every §11 default. No model of the registration had been fitted then, and no quantity of its §4 or §6 had been computed under it.

> Public copy of the execution record. Private correspondence, account access, system administration and the cluster path are omitted. Job references and relative paths describe the original study. Tests and file counts below refer to the full research workspace. The [release notes](../../replication.md) describe the public subset.

## Code, tests and release

- **New files only.** `property_energy.national_validation.supplement` (tables, fits and export on the cluster), `supplement_engine` (the registered resampling for any set of forecasts), `supplement_part_a` and `supplement_part_b` (the quantities of §4 and §6). Scripts: `scripts/paper4_national_supplement.py` with its `.sbatch` (cluster), `scripts/build_paper4_national_supplement.py` (stages `part-a`, `freeze`, `evaluate`), `scripts/report_paper4_national_supplement.py`, `scripts/build_paper4_national_supplement_map.py` and `scripts/build_paper4_national_supplement_figures.py`. Tests: `tests/test_paper4_national_supplement*.py`, 18 tests.
- **Unchanged.** `national_validation/fitting.py`, `national_validation/evaluation.py`, `modeling/paper4_training.py`, both parent documents and every file under `outputs/paper4_national_20261121/`.
- **Tests.** The full suite passed before any job was submitted and again before the evaluation code was frozen: 969 passed, 1 skipped (`outputs/paper4_national_supplement_20261223/tests_full_before_jobs.log` and `tests_full_before_evaluation.log`).
- **Release.** Code release `6a80bb9761fa3dd5` (archive SHA-256 `6a80bb9761fa3dd5ca9d9ee8f69052758d728f73dbed955271e5dea1a01e7e96`, file list in `outputs/paper4_national_supplement_20261223/release/`). Its 144 files shared with the release of the national study are byte-identical. Cluster namespace: `paper4_national_supplement_20261223/`. The national namespace was read and never written.

## Tables on CREATE (Slurm job 39520294)

The job read the development frames of the national study, whose ratings had been read at preparation on 2026-11-21, and wrote six tables: the 318 authorities with their fitting, tuning and pool rows and the number of development-pool homes rated below 55; the ten folds of §5.1; the 315 donors with the three donor rules of §5.2; the 21 donor batches; the 41 pools of §5.3 with the hash of each pool's building groups; and each authority's stock profile over housing type by construction period. The laptop copies in `outputs/paper4_national_supplement_20261223/tables/` equal the cluster files.

| Check | Value |
|---|---|
| Fitting, tuning and test-candidate rows of the 318 authorities | 1,197,747; 257,919; 373,315 |
| Authorities per fold | 32 in folds 0 to 7, 31 in folds 8 and 9 |
| Regional fitting homes | 54,370 (Wales) to 197,339 (London) |
| Fitting homes of the 315 donors | 860 to 21,466, median 2,944 |

## Part A on the laptop (step 3)

- **First run stopped before writing.** The reproduction check compared a stored percentile with the recomputed one for exact equality and found a difference in the 14th decimal place (N2 at 20% capacity and a later SAP below 69). Percentiles are interpolated between whole numbers of homes, so the check now compares percentiles and MAEs within 1e-9 and counts exactly. Nothing had been written. The console record is `part_a_console_first_run_stopped_at_check.txt`.
- **Second run, 2026-12-23T21:06:10Z.** It reproduced 25 stored values of the national evaluation for each family (the N1 to N3 counts and intervals at three capacities and two thresholds, and the accuracy table) and then wrote 12 tables and a manifest to `outputs/paper4_national_supplement_20261223/part_a/` (manifest SHA-256 `41b678d431298003669faaee06f2a36842e975b424b093c90929c540c74a9ba1`, ledger event `part_a`).
- **Map.** `scripts/build_paper4_national_supplement_map.py` drew the authority differences as a preview; the ONS boundaries are drawn only and joined to authority totals by code.

## Timing probe (step 4, Slurm job 39520791)

The probe ran on one zen2 node with 16 cores from 21:46 to 21:57 UTC on 23 December and wrote timings only (`outputs/paper4_national_supplement_20261223/probe/timings.json`, equal to the cluster file).

| Fit | Family | Fitting rows | Seconds |
|---|---|---:|---:|
| Pooled without own records, fold 0, 60 rounds of each candidate | CatBoost | 1,085,824 | 48 |
| Pooled without own records, fold 0 | Ridge | 1,085,824 | 127 |
| Donor with the smallest, median and largest pool | CatBoost | 860; 2,944; 21,466 | 52; 89; 212 |
| The same donors | Ridge | 860; 2,944; 21,466 | 6; 6; 9 |
| Pool of 2,000 | CatBoost | 2,000 | 31 |
| Pool of 512,000, 60 rounds of each candidate | CatBoost | 512,000 | 26 |

**Deviation from the order of §9.** The four fit arrays were submitted at 21:40 UTC, while the probe had been queued since 21:06 and had not started. The probe therefore did not inform the submission, which rested on the estimates of registration §8. A first probe job (39520652) was cancelled while queued and replaced by 39520791, and two two-minute test jobs of the `interruptible_cpu` partition (39520820, 39522045) were cancelled before they started.

## Fits on CREATE (step 5)

Every fit used the `paper4_training` adapter unchanged, 16 cores and the constraint `zen2|zen3`, in the partitions `cpu` and `interruptible_cpu`. Each runner writes its forecasts and a receipt when the fit has ended and returns the stored receipt when it is called again.

| Arm | Slurm array | Tasks | Fits per family | Receipts | Ran (UTC) |
|---|---|---:|---:|---:|---|
| Pooled without own records | 39521095, 39525904 | 10 folds | 10 | complete | 23 Dec 21:47 to 23:52 (folds 0 to 6); 25 Dec 01:55 to 03:19 (folds 7 to 9) |
| Donor models | 39521105 | 21 batches | 315 | complete | 24 Dec 17:05 to 17:20 |
| Pools of increasing size | 39521106 | 41 | 41 | complete | 24 Dec 16:43 to 17:31 |
| Regional models | 39521107 | 10 | 10 | complete | 24 Dec 17:00 to 17:21 |

- **Queue.** Folds 0 to 6 started between 21:47 and 22:50 UTC on 23 December. The other 75 tasks waited about 19 hours, until the afternoon of 24 December.
- **Time limits changed while queued.** At 23:11 UTC on 23 December the limits of the queued tasks were shortened, in the hope of an earlier start: donors to 1 h 15 min, regional models to 50 min, pools to 30 min, 50 min or 1 h 30 min by size, and folds 7 to 9 of the pooled model from 4 h to 1 h 45 min. The seven completed folds had taken 50 to 79 min.
- **Folds 7 to 9 ran out of time.** They started together at 16:43 UTC on 24 December on one node of the `interruptible_cpu` partition and were ended by the limit at 18:29, before the CatBoost fit of any of them had finished. They had written no forecast and no receipt. This is an error of the execution, not of the registered design. The folds were resubmitted from the same code release and with the same arguments: job 39525710 (limit 5 h), replaced while still queued by job 39525904 (limit 10 h).
- **Folds 7 to 9, second run.** Job 39525904 waited 6 h 20 min and ran from 01:55 to 03:19 UTC on 25 December on three nodes of the `cpu` partition. Each fold took 1 h 21 min to 1 h 23 min (CatBoost 4,557 to 4,696 s, Ridge 138 to 143 s) and wrote its forecasts and receipts. All 20 receipts of the arm exist.

## Export (step 5, Slurm job 39525935)

The export ran as a separate Slurm job after all fit tasks had completed. It ran on 25 December 2026 from 11:02 to 11:06 UTC (4 cores, 32 GB allocation).

- **Content.** Eleven files and 752 fit receipts (20, 630, 82 and 20 for the four arms): `forecasts.parquet` (373,315 test candidates, 86 forecast columns), the two donor matrices of 315 by 373,315 single-precision values, the donor index, the receipts and the six tables. Export manifest SHA-256 `d0f113f442e20774a1c6502023ce1785f54d65384b293eae3a6cf5517a080bdb`.
- **Copy.** The files were fetched by explicit filename between 11:16 and 11:19 UTC; each equals its hash in the export manifest, and the six tables equal those that Part A used.
- **Inspection before the freeze, without any later rating.** No forecast is missing, no test candidate occurs twice, and every row joins the registered export. Each donor's forecasts of its own test homes equal its registered local forecasts (largest difference 0 in the receipts; 3.8e-6 after single-precision storage).

## Freeze and evaluation (step 6)

- **Freeze, 2026-12-25T11:21:11Z.** `outputs/paper4_national_supplement_20261223/freeze.json`, SHA-256 `146e7165fcad568815f3e0d72ccb7deabd439ff1956f3357d284c30f1b3ed8e6` (ledger event `freeze`). It holds the hashes of the eleven export files, the tables manifest, the registration, the Part A manifest, five files of the national study and four code files: `supplement_engine.py`, `supplement_part_a.py`, `supplement_part_b.py` and `scripts/build_paper4_national_supplement.py`. The four files were not edited after the full test run of 23 December.
- **Evaluation, 11:21 to 11:39 UTC on the laptop.** It checked forecasts, code and registration against the freeze, reproduced 25 stored values of the national evaluation for each family, computed the quantities of registration §6 with 1,000 registered draws and wrote 12 tables, `summary.json` and a manifest to `results/` (manifest SHA-256 `5ebbba07b8e9dd36b6d18b5703dc1ef607bddd7ff8cd9dd2a27432b91dab0fe9`, ledger event `evaluation`). The five files of the national study had the same hashes after the run; the national ledger holds events 0 to 17 as before.
- **Independent check.** `outputs/paper4_national_supplement_20261223/verify_part_b.py` recomputed 128 point values with plain pandas: the counts agree exactly and the MAEs within 3.8e-10. It also checked the 752 receipts against the fold, region, pool and donor tables (`verification_part_b.json`). One line of the script was corrected before it could run: it had asked the registered forecast file for the earlier rating, which is a column of the test map. The script had not run before and is not part of the frozen code.

## Statements S1 to S3

CatBoost, the 307 authorities of N1 (341,741 test homes, 16,920 of them later rated E to G), 34,043 places at 10% capacity. Differences are the first arm minus the second, with 95% intervals.

| Statement | Listed later E–G homes | Difference | Criterion | Supported | MAE difference |
|---|---|---:|---|---|---:|
| S1, pooled without own records against own | 8,899 against 8,170 | +729 (621 to 824) | interval above zero | yes | −0.274 (−0.284 to −0.265) |
| S2, shared against pooled without own records | 8,899 against 8,899 | 0 (−54 to +45) | within ±340 | yes | −0.013 (−0.015 to −0.011) |
| S3, nearest-stock donor against own | 7,906 against 8,170 | −264 (−374 to −154) | interval below zero | yes | +0.161 (0.149 to 0.173) |

- **Other settings.** For CatBoost each criterion is also met at 5% and 20% capacity and for a later SAP below 69. For Ridge 17 of the 18 combinations meet their criterion; S1 at 5% capacity and a later SAP below 69 does not (+112, −3 to +211).
- **Eight authorities reported separately.** The pooled model without own records and the own model do not differ (−31, −77 to +16); the nearest-stock donor lists 105 fewer (−163 to −56).

## Other results of §6 in brief

Selected results for CatBoost and the 307 authorities follow.

- **Borrowed models.** Over 96,398 pairs of a donor and a target the borrowed model's MAE is 0.355 points higher than the own model's on average, and it is lower in 25.1% of the pairs. Coverage is 46.7% with the nearest-stock donor, 45.0% with the largest donor of the region and 43.8% with the largest overall, against 48.3% for the own model and 45.0% for the earlier rating. The donor with the lowest test MAE (a bound) has MAE 4.840 and coverage 47.6%.
- **Pool size.** A random national pool matches the MAE of the local models at 4,827 homes (4,420 to 5,213) and their listed E–G homes at 7,043 (5,101 to 11,015). A pool of 128,000 homes has MAE 4.889 and coverage 51.5%, against 4.836 and 52.6% for the shared model and 5.124 and 48.3% for the local models.
- **Decomposition.** Local minus shared MAE is 0.288: specialisation −0.035 (−0.043 to −0.026) and quantity +0.323 (0.316 to 0.329). Specialisation is −0.287 in Wales and between −0.102 and +0.105 in the English regions. The median exchange rate is 1.33 (quartiles 0.46 and 6.80). For 26 authorities no pool size reaches the local model, nine of them in Wales.
- **Regional models.** Over the 307 authorities the regional models list 105 fewer E–G homes than the shared model (−189 to −41) and have an MAE 0.045 higher. The Welsh model has the lower MAE (−0.122, −0.151 to −0.093) and the South West model too (−0.023, −0.039 to −0.006).
- **Expectations of §6.** A borrowed model is less accurate on average, as expected, though not in a quarter of the pairs. The pooled model without own records is close to the shared model. The median exchange rate lies inside 1 to 10, near its lower end. The Welsh regional model does better than match the national one.

## Fits in the receipts

- **One training code and one set of libraries.** Every receipt carries the hash of `paper4_training.py` (`d426ab2e…`), CatBoost 1.2.10 and scikit-learn 1.6.1, on 16 cores of 15 nodes.
- **Fitting time.** CatBoost: 37,162 s for the ten pooled fits (2,724 to 4,696 s each), 9,557 s for the 315 donors, 4,803 s for the 41 pools and 4,693 s for the ten regional models. Ridge: 1,182, 1,684, 290 and 81 s.
- **Rounds.** The ten pooled CatBoost models selected 1,990 to 2,000 rounds, four of them the last registered round, as the registered shared model did. Two regional models, one pool and one donor also selected the last round.

## Report and previews

- **Report.** `outputs/paper4_national_supplement_20261223/report_zh.md`, written by `scripts/report_paper4_national_supplement.py --head report_head_zh.md` from the stored tables after their manifests are checked. Its summary states each number of the head from a stored table or a fit receipt.
- **Previews.** `outputs/figures/paper4_national_supplement_previews_20261223/`: `b_options`, `b_pool_size` and `b_transfer_loss` (`scripts/build_paper4_national_supplement_figures.py`, with the hashes of their source tables in `b_figures.json`) and the map of Part A. They are previews for the report, not manuscript figures.
- **Scripts changed after the evaluation.** The report script (a zero is printed without a sign; decimals of the quartile table), the figures script (placement of two labels; a minus sign) and the one line of `verify_part_b.py`. None is part of the frozen code, and none computes a result.

## Cost

The accounting record of every job is `outputs/paper4_national_supplement_20261223/cluster/sacct_20261225T1125Z.txt`.

| Part | Estimate of §8 (core-hours) | Used |
|---|---:|---:|
| Pooled model without own records | about 150 | 177.5, and 84.3 lost with the first run of folds 7 to 9 |
| Donor models | about 60 | 57.3 |
| Pools of increasing size | about 30 | 36.8 |
| Regional models | about 20 | 24.4 |
| Tables, probe and export | – | 3.5 |
| Total | about 270 (200 to 400) | 383.8 |

## Deviations from the registration

1. The fit arrays were submitted before the timing probe had run (§9 step 4 before step 5).
2. The time limits of queued tasks were shortened, folds 7 to 9 ran out of time and were fitted again from the same release with the same arguments. Their forecasts come from the second run.
3. The cost exceeded the estimate of §8 and stayed inside its range.

No arm, quantity, criterion or reporting rule of the registration was changed. No module under `src/` changed after the full test run of 23 December (969 passed, 1 skipped), so the suite was not run again.

## Manuscript update

After this evaluation, the 25 December 2026 revision incorporated these analyses as subsequent comparisons (§9 step 7).
