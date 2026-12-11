# Paper 4 national reassessment screening: registration

Date: 2026-11-21
Status: Approved by the author on 2026-11-21, with every §9 default unchanged. The approval authorises §7 steps 1–3 and the preflight report. Reading an earlier rating and every later step need the author's recorded go decision of §7 step 4.
Decisions recorded before the approval, all on 2026-11-21: the national route and the storage location; then access, storage and the source, recorded in §2. No member of the national archive was opened before the approval.
Parent designs: `2026-11-19-paper4-two-authority-external-validation.md` and `2026-11-19-paper4-external-execution.md` (windows, pairing, roles, fitting and screening procedure); `2026-11-14-paper4-segment-pooling-registration.md` (families, arms, training adapter, ledger and freeze pattern).

## 1. Decision and scope

The two-authority extension of 19 November tested the Paper 4 screening comparison in Leeds and in Brighton and Hove on 6,825 reassessed dwellings. This study repeats that comparison in every local authority of England and Wales held in the government register, and adds one arm: a model shared by all authorities. It is a separate, separately registered extension of Paper 4. It changes no WP1–WP5 artefact, no output of the six-authority study (`outputs/paper4_segment_pooling_20261114/`) and no output of the two-authority extension (`outputs/paper4_external_20261119/`). The hashed Paper 4 modules stay as they are; fits use the `paper4_training` adapter unchanged.

The study asks four questions about dwellings that have an earlier certificate and a later registered reassessment:

1. How many later low-rated dwellings does a stock-wide model find that the register's earlier rating misses?
2. Do housing-type weights change that number?
3. Where an authority has few reassessed dwellings to learn from, does a model shared across authorities find more than the authority's own model?
4. How do the answers vary with authority size, housing type, tenure and assessment period?

Outputs go to `outputs/paper4_national_20261121/` on the laptop and to the CREATE namespace of §2, with the study's own hash-chained ledger.

## 2. Source, storage and sealing

**Source.** The full domestic archive of the [government service](https://get-energy-performance-data.communities.gov.uk/data-access-options), which regenerates it on the first day of each month. The author downloaded it on 21 November 2026 to `data/domestic-csv.zip`: 8,317,784,039 bytes, SHA-256 `66e0f37f665b070d1ebc9326f0e2304e75829a0bfdbd7ca5b2d9337b2c058494`, members dated 1 November 2026. It holds 19 yearly certificate files (2008–2026, 27.6 GB uncompressed) and 19 yearly recommendation files. The study reads the certificate files only. That one archive is the study's fixed source.

**Location.** On the author's instruction the archive is copied by explicit filename to `<project-space>/paper4_national_20261121/intake/`, and all processing and fitting run on CREATE. The namespace is shared with the project group, whose three members take part in the project. The author confirmed on 2026-11-21 that scratch may hold these data. For this study only, this replaces the local-intake rule of the 19 November design and the rule that `data/` is never sent to the cluster. Every other file under `data/` stays on the laptop, and the local archive is unchanged.

**Licence and personal data.** The service states that address-level records are personal data and that the address and postcode fields carry the Ordnance Survey and Royal Mail notice, which permits research on the energy efficiency of buildings. Addresses, postcodes and UPRNs identify dwellings and buildings inside the namespace. They enter no model table, leave the namespace in no file and appear in no output.

**Split.** One Slurm job reads the archive once and writes three tables:

- metadata: identity fields, authority, region, country, dates, report type, tenure and the source columns of the 17 descriptors;
- earlier ratings: the rating, cost and quality fields of certificates lodged before 1 October 2023;
- later ratings: the same fields of certificates lodged from 1 October 2023, written only as GnuPG public-key ciphertext.

The key pair is generated on the laptop and the private key stays there. After the job's counts and hashes are verified, the archive is replaced by its ciphertext under the same key. From that point the cluster holds no readable rating lodged in the test window. The job prints and summarises no rating value.

**Backup.** The author decided on 2026-11-21 to keep no backup for now. Scratch storage on CREATE is not backed up and the service replaces the archive each month, so the recorded SHA-256 identifies the study's source and the file under `data/` is its only other copy for as long as the author keeps it.

## 3. Units, windows and roles

The 19 November design applies unchanged, authority by authority:

- **Dwellings.** UPRN together with unit and normalised address evidence; the latest certificate per snapshot, ordered by inspection date, lodgement time and certificate number; an invalid selected certificate has no replacement.
- **Windows.** Development: earlier certificate lodged before 1 October 2020, follow-up inspected and lodged from 1 October 2020 to 30 September 2023. Test: earlier certificate lodged before 1 October 2023, follow-up from 1 October 2023 to 30 September 2026.
- **Pairs.** The follow-up is an existing-dwelling assessment (`report_type` 2), and the nonempty normalised address and postcode agree across the two certificates.
- **Roles.** Building groups are formed across the three snapshots. The first eight bytes of SHA-256 of `paper4-external|42|<authority>|<building group>` modulo 100 assign train (0–69), validation (70–84) and test (85–99). Development uses the train and validation groups of the earlier window; evaluation uses the test groups of the later window.
- **Authority.** The `local_authority` code in the archive. Records with a null code are counted and excluded. Where the 2023 reorganisations leave one area under two codes, the codes are merged with the public ONS lookup during the preflight, before any rating is read.
- **Large groups.** Building groups above 500 dwellings are excluded from every role and counted by authority (§9).

The reader must reproduce the 19 November inventories of Leeds and Brighton and Hove. Each difference is traced to records present in one source only and reported before fitting. A difference above 1% of the pairs in any role stops the run for the author's decision.

## 4. Authorities and prior access

Every authority in the archive enters the label-free preflight. Public lodgement counts suggest about 310 authorities with complete series and about 370,000 test dwellings; the preflight replaces these estimates with counts.

- **Primary set.** Authorities whose test-window ratings this project has never read.
- **Previously read set.** Westminster, Bristol, Manchester, Liverpool, Birmingham and Solihull (later ratings partly read in the six-authority study), and Leeds and Brighton and Hove (read on 19 November). They are fitted and reported separately and enter no primary estimate.
- **Local model.** An authority has a local model when its development pool holds at least 1,000 dwellings in at least 150 building groups after cleaning. Smaller authorities are evaluated with the shared model and the earlier rating.
- **Size classes of the development pool.** Below 1,000; 1,000–3,999; 4,000–7,999; 8,000 and above. The public counts place about 3, 174, 97 and 36 authorities in them.
- **Per-authority reporting.** Screening estimates are shown for authorities with at least 200 eligible test dwellings. Every authority contributes to the national totals.

## 5. Models and fitting

The target is SAP. The families are Ridge, Random Forest, XGBoost and CatBoost, with the full WP1 grid, seed, early stopping and operational clipping, on 16 cores of zen2 or zen3 nodes. Model inputs are the 17 `MODEL_FEATURES` of the earlier certificate.

- **C, earlier rating.** The SAP of the earlier certificate carried forward.
- **L, local stock-wide model.** One model per family and authority, fitted on the train role and tuned on the validation role.
- **W, local housing-type weights.** For House and for Flat where the development pool holds 2,000 dwellings in 300 building groups of that type: weights 0, 0.1, 0.25, 0.5 and 1, chosen by three-fold out-of-fold absolute error with ties resolved towards the larger weight. Other types take the L prediction.
- **S, shared model.** One model per family, fitted on the train rows of all authorities together and tuned on their validation rows together. It has the same 17 inputs and no authority identifier.

The frozen six-authority rule scores every eligible housing-type segment before any later rating is read; its ranking is reported descriptively.

## 6. Quantities and hypotheses

**Screening.** In each authority the nominated list is the lowest predicted 10% of eligible test dwellings, rounded down, with ties broken by the outcome-independent row number. A hit is a nominated dwelling whose later SAP is below 55. The national count is the sum of hits over authorities.

**Primary hypotheses**, each for CatBoost and each with its own verdict:

- **N1, model against register.** Over primary authorities with a local model, L finds more later low-rated dwellings than C. Met when the 95% interval of the national difference in hits lies above zero.
- **N2, housing-type weights.** Over primary authorities with at least one eligible type, W and L find the same number. Met when the 95% interval of the national difference lies within one hit per 100 nominations either way.
- **N3, shared against local.** Over primary authorities in the 1,000–3,999 class, S finds more than L. Met when the 95% interval of the national difference lies above zero.

**Inference.** Whole building groups are resampled with replacement within each authority, 1,000 paired draws, seed 42. Each draw reranks the repeated dwellings, recomputes each authority's capacity and sums over authorities. Intervals are percentile intervals. The authorities are a census and are not resampled.

**Secondary quantities, without verdicts.**

- The three contrasts for Ridge, Random Forest and XGBoost, at 5% and 20% capacity, and for later SAP below 69.
- S against L in the two larger size classes, and S against C in authorities without a local model.
- MAE, RMSE and R² of every arm.
- Hits and misses by housing type, tenure of the earlier certificate, size class, region and country, and follow-up lodgement before or from 15 June 2025.
- The distribution over authorities of each per-authority difference.
- The previously read set, reported apart.

Tenure, region and country are reporting strata from non-model register columns. They define no input, segment, weight or selection.

## 7. Order of operations and outcome access

0. Copy of the archive to the namespace, hash check and member listing (§2). This step opens no member and precedes approval.
1. The author approves this registration. The key pair is generated on the laptop and the public key copied to the namespace.
2. Split job, verification, encryption of the cluster copy of the archive.
3. Label-free preflight: pair inventories, roles, group sizes, code merges, eligibility and the Leeds and Brighton reproduction. No rating is read.
4. Execution record with the final authority list, exclusions, size classes and compute plan. The author's recorded go decision follows the preflight report and precedes the first read of an earlier rating.
5. Preparation: cleaning with the earlier ratings, model tables without identifiers, partitions.
6. Fits on CREATE and assembly of the forecasts.
7. Freeze: hashes of forecasts, maps, rule scores, protocol, code and the sealed table.
8. One-time unsealing on the laptop: the author's private key decrypts the sealed table, the registered follow-up certificates are selected and cleaned, and the evaluation runs. A second run is refused.
9. Report.

The laptop writes the ledger, the freeze and the evaluation. It holds the code, the key, the forecasts, the selected later ratings and the results.

## 8. Reporting rules and limits

- Results describe dwellings with an earlier certificate and a later registered reassessment. They are not extrapolated to dwellings without a reassessment.
- The capacity and the SAP thresholds are research choices.
- The data record certificates. They hold no completed retrofit, household income, bill or carbon saving.
- RdSAP 10 applies to assessments from 15 June 2025; results are shown on both sides of that date.
- Any analysis of the later ratings beyond §6 is labelled as made after the unsealing.
- A defect is handled as in registration §10 of the six-authority study: the namespace is preserved, an amendment is documented and the corrected run is reported as such.

This registration covers SAP only. EI, a deprivation or other area join, any new model input and any change of the manuscript's target journal each need their own decision.

## 9. Decisions for the author before approval

Each item states the default that approval adopts.

1. **Primary hypotheses.** N1–N3 as in §6, with the N2 margin of one hit per 100 nominations.
2. **Previously read authorities.** The eight authorities of §4 stay outside every primary estimate.
3. **Local-model minimum and size classes.** 1,000 dwellings in 150 building groups; classes as in §4.
4. **Large building groups.** Groups above 500 dwellings are excluded and counted, in place of the manual review used for single cities.
5. **Target.** SAP only.
6. **Tenure and the second threshold.** Tenure of the earlier certificate is a reporting stratum; later SAP below 69 is a secondary threshold.
7. **Sealing.** Public-key encryption of the later ratings and of the cluster copy of the archive; evaluation on the laptop. The alternative is the two-authority procedure without encryption: the later ratings stay readable in the shared namespace and the ledger records that nothing read them before the freeze.
8. **Gate.** The go decision of §7 step 4 after the preflight report.

Decided by the author on 2026-11-21 and recorded in §2: the namespace is shared with the project group, scratch may hold the register, and no backup is kept for now.
