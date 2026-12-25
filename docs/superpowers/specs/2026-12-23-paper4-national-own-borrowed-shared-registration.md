# Paper 4 national test: own, borrowed and shared models (supplementary registration)

Date: 2026-12-23
Status: Approved on 23 December 2026 with all defaults in §11, authorising steps 2–6 of §9. At approval no new model under this protocol had been fitted and none of the quantities in §§4 and 6 had been computed under it. Section 2 records the preliminary work already seen. The manuscript revision was a separate decision.
Parents: `2026-11-21-paper4-national-census-registration.md` and `2026-11-21-paper4-national-execution.md`. Both files, `national_validation/evaluation.py`, the training adapter `modeling/paper4_training.py` and every file under `outputs/paper4_national_20261121/` stay as they are. This registration adds no hypothesis to N1–N3 and changes none of their results.

> Public copy of the protocol fixed before the additional fits. The national test had already been evaluated. Private correspondence and the cluster path are omitted. Paths below refer to the study environment. See the [execution record](2026-12-23-paper4-national-supplement-execution.md) and [release notes](../../replication.md).

## 1. Purpose and standing of the results

A city can train a model on its own records, use a model trained elsewhere as it stands, or share a model with other cities. The manuscript shows that the shared model performed best. We ask three further questions.

1. how a model trained elsewhere and used directly compares with the other two;
2. under what conditions an authority's own model is the better one, and under what conditions the shared model is;
3. how far the cost of a shared model can be reduced.

Training by housing type stays in the paper as a question of its own. It left the title, which is now *Cities model housing energy performance better together than alone*.

**Standing.** The later ratings of the test window were read once on 2026-11-22 and have been analysed since (§2). Every result of this registration is therefore a subsequent analysis. The manuscript reports it as computed after the later ratings had been read, and N1–N3 remain the only registered tests of the national study. What this document fixes in advance is narrower: the models of §5 have not been fitted, so their forecasts do not exist, and the arms, quantities, criteria and reporting rules below are fixed before they do.

## 2. What was known when this was written

- **Registered evaluation (2026-11-22):** N1–N3 and the secondary quantities of the parent registration §6.
- **Later analyses:** the rural urban grouping (2026-12-07) and the review places that two lists fill with different homes (2026-12-10).
- **Exploratory look of 2026-12-23,** from the frozen forecasts and the stored outcome cache. It first reproduced the stored accuracy table and the stored N1 and shared-against-local intervals exactly. Its scripts and outputs are in `outputs/paper4_national_supplement_20261223/exploratory_20261223/`. For CatBoost over the 307 authorities with a local model it showed:
  - the shared model has the lower MAE in 280 authorities and the local model in 27, five of them beyond 1.96 standard errors (four in Wales, and Sefton);
  - the MAE difference is −0.55 points at 1,000–1,499 pool homes and −0.23 to −0.26 from 4,000 to 20,000;
  - Wales has the smallest difference (−0.12); the English regions have −0.22 to −0.39;
  - a weighted mix of the local and shared forecasts does not improve on the shared forecast (4.833 against 4.836), except in the eight authorities reported separately;
  - the shared Ridge model lists 228 more later E–G homes than the local CatBoost models (127 to 345);
  - to reach the coverage of the shared list at 10% capacity, local lists need 11.7% and lists based on the earlier rating 12.9%;
  - the MAE difference is −0.42 where a home's housing type is under 5% of the authority's test homes and −0.26 where it is 60% or more;
  - the coverage difference is about 6 points in authorities with fewer than 60 later E–G test homes and about 3 points with 60–199.

Part A states these quantities again with their intervals and checks. Its classes follow this look, and §4 says where a definition differs. No forecast of §5 existed when the statements of §6 were written.

## 3. Scope and boundaries

- **Target and families.** SAP. CatBoost is the primary family, as registered, and Ridge the secondary one, as the linear contrast. XGBoost and Random Forest are not refitted: their shared fits took 28 h 17 min and 20 h 41 min and were no more accurate than CatBoost.
- **Inputs.** The 17 `MODEL_FEATURES` of the earlier certificate, as registered. No authority identifier, no region and no earlier rating enters any model (§11, items 7 and 8).
- **Data.** Fitting uses the development window only. The later ratings of the test window are read from the stored cache on the laptop and nowhere else.
- **Authorities.** All 318. The eight authorities reported separately stay in every pool and serve as donors, as they do in the registered shared model; as targets they are reported apart.
- **Code.** New modules only. The hashed Paper 4 modules, `national_validation/fitting.py` and `national_validation/evaluation.py` are imported and never edited.

## 4. Part A: analyses of the frozen forecasts (no new fit)

Unless stated, the population is the 307 authorities with a local model outside the eight reported separately (the N1 set, 341,741 test homes), the family is CatBoost with Ridge alongside, the capacity is 10% and the threshold a later SAP below 55. "Shared" and "local" are the registered arms S and L.

**A1. Differences by authority.** For each authority, MAE(shared) − MAE(local) and the listed later E–G homes of the shared list minus those of the local list, each with the 2.5th and 97.5th percentiles of the registered draws within the authority. Reported:

- the number of authorities with the lower shared MAE, with an interval wholly below zero and with one wholly above zero;
- the standard deviation of the MAE difference between authorities after sampling variance is removed (DerSimonian–Laird, with the variance over the draws as each authority's sampling variance);
- the pooled differences by eight classes of the development pool (1,000–1,499; 1,500–1,999; 2,000–2,999; 3,000–3,999; 4,000–5,999; 6,000–7,999; 8,000–11,999; 12,000 and above), by the nine English regions and Wales, and by the rural urban classes of the 2026-12-07 analysis;
- a map of the authority differences, with the ONS boundaries of Figure 2 drawn only and joined to authority totals by code.

**A2. Where the homes sought are rare.**

- *Housing type.* Homes are grouped by the share of their authority's development pool that has their housing type (stored `pool_by_type`): below 5%, 5–15%, 15–30%, 30–60%, 60% and above. Reported: MAE of the local and shared models and their difference. The exploratory look took the share among the authority's test homes; the development pool is what a local model learns from.
- *Local examples of the target.* Authorities are grouped by the number of development-pool homes whose development-window rating was below 55, the examples a local model could learn the target from: classes fixed at the quintiles of that count. Reported: coverage of the earlier rating, local and shared lists. The count comes from one authority-level table written on CREATE from the development frames (§7). The same table by the number of later E–G test homes (below 20, 20–39, 40–59, 60–99, 100–199, 200 and above) is given beside it, because the exploratory look used it.
- *Rarity of the target.* The relative difference in listed homes between the shared and local lists at a later SAP below 55 and below 69, from the stored contrasts.

**A3. Cost.**

- *Algorithm against data.* Shared Ridge minus local CatBoost: listed E–G homes and MAE, with intervals.
- *Fitting time.* The summed time of the 315 final stock-wide local fits of each family and the time of its shared fit, from the stored receipts, at 16 cores.
- *Review places for equal coverage.* For capacities from 5.0% to 20.0% in steps of 0.1, coverage of the earlier rating, local and shared lists. Reported: the smallest capacity at which the local lists and the earlier-rating lists reach the coverage of the shared lists at 10%, the smallest at which the shared lists reach theirs, and the corresponding numbers of places, with intervals.

**A4. What a local model adds to the shared one.** Forecasts α × local + (1 − α) × shared for α from 0 to 1 in steps of 0.1: MAE and coverage by the three registered size classes and for the eight authorities. The α with the lowest error is found on the test homes, so it is a bound on what a local model could add and is reported as such.

## 5. Part B: new fits

Every fit uses the `paper4_training` adapter unchanged, with the registered grid (CatBoost: depth 6 or 8, L2 3 or 10, up to 2,000 rounds; Ridge: alpha 0.1, 1 or 10), seed, early stopping and clipping, on 16 cores of zen2 or zen3 nodes. Fitting and tuning rows are the final-stage roles of the registered `partitions.json` of each authority. The prediction rows are the test candidates of the registered export (373,315 homes).

**5.1 Pooled model without the authority's own records.** The 318 authorities are ordered by the SHA-256 of `paper4-supplement|pooled-without|<authority code>`; the authority at position *i*, counted from 0, belongs to fold *i* mod 10. The model of fold *k* is fitted on the fitting rows of all authorities outside the fold, tuned on their tuning rows and forecasts the test candidates of the authorities in the fold. Each test home therefore has one forecast from a model that has seen no record of its authority. Each fold's pool holds about nine tenths of the national pool; §5.3 measures what a pool of that size loses.

**5.2 One other authority's model.** The donors are the 315 authorities with a local model. Each donor's stock-wide local model is fitted again as registered (arm L) and forecasts the test candidates of all 318 authorities. Before export, its forecasts for its own test homes must equal the stored L forecasts within 1e-9; a larger difference stops the run. For a target authority, the donor is chosen by rules that use no rating of the test window:

- *nearest stock:* the donor with the smallest total variation distance between the two authorities' shares of development-pool homes over housing type by construction period (the TA segments of `paper4_design.segment_frame`, with unrecorded values as one class);
- *largest in the region:* the donor with the largest development pool among the other authorities of the target's region;
- *largest overall:* Birmingham, and Leeds for Birmingham;
- *all donors:* the mean and quartiles over every other donor;
- *best in hindsight:* the donor with the lowest test MAE. This uses the later ratings and is a descriptive bound.

For every ordered pair of donor and target, the transfer loss is the donor's MAE on the target's test homes minus that of the target's own model. It is related to the stock distance, to the base-2 logarithm of the ratio of the two development pools and to whether both lie in one region (Spearman correlations and a weighted least-squares fit), descriptively.

**5.3 Pools of increasing size.** For replicate *r* (1 to 5), the fitting building groups of all authorities are ordered by the SHA-256 of `paper4-supplement|pool|<r>|<authority code>|<building group>`. The pool of size *m* is the shortest prefix of that order that holds at least *m* homes, so the pools of one replicate are nested. Its tuning rows are the prefix of the same order over the tuning building groups that holds at least *m* × 257,919 / 1,197,747 homes, the national ratio. Sizes: 500; 1,000; 2,000; 4,000; 8,000; 16,000 (five replicates each); 32,000; 64,000; 128,000 (three each); 256,000; 512,000 (one each): 41 models per family. The registered shared model is the pool of 1,197,747. The authorities with a local model hold 860 to 21,466 fitting homes, median 2,944, so the sizes bracket every authority. A random national pool includes an authority's own records in proportion to its share of the national pool (0.24% at the median).

**5.4 Regional models.** One model for each of the ten values of the archive's `region` column (the nine English regions and Wales), fitted on the fitting rows of the region's authorities, tuned on their tuning rows and forecasting their test candidates. The regional development pools hold 66,082 (Wales) to 239,411 (London) homes.

## 6. Quantities, criteria and inference

**Inference.** As registered: whole building groups are resampled with replacement within each authority, 1,000 paired draws, generator `default_rng([42, crc32(authority)])`; each draw reranks the repeated homes and recomputes each authority's capacity; intervals are the 2.5th and 97.5th percentiles; authorities are a census and are not resampled. For the pools of §5.3, a draw's value is the mean over the replicates of that size, and the range over replicates is reported beside it.

**Three statements with criteria fixed here.** Each concerns CatBoost, the N1 set, 10% capacity and a later SAP below 55, compares listed later E–G homes and is reported with the difference in MAE and in coverage. They are criteria for subsequent analyses, set before the models exist.

- **S1, pooled without own records against the own model.** The pooled model of §5.1 lists more later E–G homes than the local model. Supported when the 95% interval of the difference lies above zero.
- **S2, own records inside the pool.** The registered shared model and the pooled model of §5.1 list the same number. Supported when the 95% interval of the difference lies within one home per 100 listed homes either way, the margin of N2.
- **S3, one other authority's model against the own model.** The nearest-stock donor's model lists fewer later E–G homes than the local model. Supported when the 95% interval of the difference lies below zero.

**Descriptive quantities, without criteria.**

- S1–S3 for Ridge, at 5% and 20% capacity and for a later SAP below 69; S3 for the other donor rules; all of them for the eight authorities reported separately and, where defined, for the three authorities without a local model.
- *Pool size, nationally.* MAE and coverage of the pooled model at each size over the N1 set. The break-even size is the pool size at which the pooled model's MAE, and separately its listed E–G homes, equal those of the local models, by linear interpolation in log2 *m* between neighbouring sizes.
- *Pool size, by authority.* With MAE_c(*m*) the pooled model's MAE on the test homes of authority *c*, interpolated in log2 *m*, and *n_c* the authority's fitting homes:
  - specialisation: MAE_c(local) − MAE_c(*n_c*), the effect of the homes being the authority's own at equal number;
  - quantity: MAE_c(*n_c*) − MAE_c(shared), the effect of their number;
  - their sum is the registered difference MAE_c(local) − MAE_c(shared), the signs following Eq. (2) of the manuscript;
  - break-even pool *m\*_c*: the smallest pool size at which MAE_c(*m*) is at most MAE_c(local), reported as above the national pool where no size reaches it;
  - exchange rate: *m\*_c* / *n_c*, the number of pooled records that match one local record.

  Reported: medians and quartiles over authorities, the share of authorities for which a pool of size *m* has the lower MAE as a function of *m*, and specialisation by region and by the classes of A2.
- *Regional models.* For each region, the regional model minus the shared model, minus the local models, and minus a random national pool of the region's size (interpolated from §5.3), in MAE and listed E–G homes.

**Expectations, stated for the record and not as criteria.** A model borrowed from one authority is less accurate than the authority's own; the pooled model without own records is close to the shared model; the median exchange rate lies between 1 and 10; Wales is the region where a regional pool is most likely to match the national one.

## 7. Access, integrity and checks

- **Cluster.** A new namespace, `paper4_national_supplement_20261223/`. It reads `inputs/`, `private/<authority>/eligible.parquet`, `assembled/` and `exports/` of `paper4_national_20261121` and writes nothing there. The sealed tables are not touched; no rating of the test window is readable on the cluster.
- **Development ratings.** The fits and the authority-level table of A2 read the development frames whose ratings were read at preparation on 2026-11-21. The supplement keeps its own ledger of jobs, input checksums and output hashes, and adds no event to the national ledger.
- **Laptop.** Outputs go to `outputs/paper4_national_supplement_20261223/`. A freeze record lists the hashes of every new forecast file, the fold table, the donor table, the pool orders, this document and the code before any new forecast is compared with a later rating. The evaluation reads `outputs/paper4_national_20261121/private/test_quality.parquet` after checking its hash against `test_access.json`. Nothing is decrypted.
- **Reproduction before results.** The evaluation code must reproduce the stored N1–N3 counts and intervals and the stored accuracy table. The donor fits must reproduce the stored local forecasts (§5.2). The shared forecasts are taken from the frozen export, not refitted.
- **Leakage checks.** No test row lies in a fitting or tuning set; no row of a fold's authorities lies in that fold's fit (§5.1); every pool of §5.3 consists of whole building groups.
- **Tests.** Unit tests on synthetic data cover the fold table, the nested pools, the donor rules, the interpolation and break-even rule, the capacity search and the between-authority estimator. The full suite passes before any job is submitted.
- **Defects.** As in the parent registration §8: the namespace is preserved, an amendment is documented and the corrected run is reported as such.

## 8. Compute and storage

Estimates from the recorded times of the national study (shared CatBoost 1 h 03 min on 1,197,747 rows; 315 final local CatBoost fits 2 h 52 min in total; shared Ridge 2 min), at 16 cores:

| Part | Fits per family | Core-hours (CatBoost) |
|---|---:|---:|
| 5.1 pooled without own records | 10 | about 150 |
| 5.2 donor models | 315 | about 60 |
| 5.3 pools of increasing size | 41 | about 30 |
| 5.4 regional models | 10 | about 20 |

Ridge adds minutes. With a timing probe the total is about 270 core-hours, between 200 and 400 if CatBoost's time does not scale with rows as assumed. The fits of the national study used 1,776 core-hours (971 local and 805 shared, execution record).

The laptop receives the forecasts by explicit filename: the donor forecasts as two matrices of 315 by 373,315 values in single precision (about 0.9 GB for the two families) and the other arms as columns (about 0.2 GB). No address, postcode or UPRN leaves the cluster.

## 9. Order of operations

1. The author approves this registration or changes the defaults of §11.
2. Code and tests on the laptop.
3. Part A on the laptop, with the authority-level table of A2 from CREATE.
4. Timing probe on CREATE: one fold of §5.1 for 60 rounds of each candidate, three donors, one small and one large pool. It writes timings only.
5. Fits on CREATE; export to the laptop with hashes.
6. Freeze, evaluation and a report to the author with every quantity of §4 and §6.
7. The manuscript revision is decided after the report.

## 10. Reporting rules and limits

- Every result is reported as computed after the later ratings had been read, stated once in the Methods as for the other later analyses. S1–S3 are described as criteria fixed before the new models were fitted, never as registered tests of the national study.
- Results describe homes with an earlier certificate and a later registered reassessment.
- The manuscript reports the error of the predicted next assessment and review-list coverage, with the local model as reference; counts of listed homes are test statistics.
- A result that contradicts an expectation of §6 is reported as it is.
- Quantities that use the later ratings to choose (the best donor, the best mixing weight) are labelled as bounds.
- The break-even sizes and exchange rates rest on interpolation between the sizes of §5.3 and on random national pools; they are not estimates for a coalition of named authorities.

## 11. Decisions for the author before approval

Each item states the default that approval adopts.

1. **Families.** CatBoost primary and Ridge secondary; no new XGBoost or Random Forest fit.
2. **Pooled model without own records.** Ten folds of authorities with the full grid. Leaving out one authority at a time would need 318 pooled fits.
3. **Donor rules.** Nearest stock, largest in the region, largest overall, all donors and best in hindsight. No rule uses distance or adjacency on a map, which keeps the boundaries a drawing aid.
4. **Pools.** Random national pools of whole building groups at the eleven sizes of §5.3. Coalitions of named authorities are not run; the regional models are the realistic coalition.
5. **Regions.** The archive's `region` column.
6. **The eight authorities reported separately.** In every pool and among the donors; reported apart as targets.
7. **No authority identifier.** A shared model with an authority indicator is the standard multilevel form of partial pooling, and a referee may ask for it. It is a spatial field, which the model boundary excludes, so it is not run unless the author decides otherwise.
8. **No earlier rating as an input.** The decision of 2026-11-23 stands.
9. **Criteria.** S1–S3 as in §6, with the N2 margin for S2.
10. **Storage.** Donor forecasts for both families on the laptop (about 0.9 GB). The alternative keeps the CatBoost matrix only.
11. **Gate.** Approval authorises steps 2–6. The alternative adds the author's go after the Part A report and the timing probe.
12. **Not run.** A rule by which each authority chooses between its own and the shared model: with the best choice in hindsight for every authority, the national MAE would improve by under 0.01 points.

This registration covers the national test only. EI, the six-city comparison, any new model input and the restructuring of the manuscript each need their own decision.
