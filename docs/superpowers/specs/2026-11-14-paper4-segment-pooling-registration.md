# Paper 4 Segment Pooling Study: Registration

Date: 2026-11-14
Status: Approved by the author on 2026-11-14, with every §15 default
unchanged. The approval authorises the preflight, reproduce and pilot stages
(§10, steps 0–2) only. The development stage and every later step need a
second, recorded author decision after the pilot report (§10, step 3).
Gate decision, 2026-11-15: go, with the registered
scope unchanged and every family fitted on the CPU nodes of King's CREATE HPC.
The decision, its reasons and the cluster reproduction record are in §16.
Clarification recorded before any Paper 4 outcome was read (2026-11-14): WP1
selected grids and early-stopped on the validation rows of the
`model_knn_development` role (4,654 dwellings of
`outputs/uncertainty_aware_v1/protocol/validation_allocation.csv`), not on the
whole validation partition. The reproduction requirement of §4 therefore uses
exactly those rows; no design choice changes.
Parent designs:
`docs/superpowers/specs/2026-07-17-epc-cleaning-building-grouped-split-design.md`,
`docs/superpowers/specs/2026-07-26-six-model-explainability-uncertainty-selection-design.md`,
`docs/superpowers/specs/2026-08-15-wp5-final-evaluation-writing-design.md` (§8.2
closest-greedy allocation),
`docs/superpowers/specs/2026-10-09-paper2-seam-diagnosis-and-repair-amendment.md`
(never-read pool, ledger, freeze and unsealing pattern).
Companion plan:
`docs/superpowers/plans/2026-11-14-paper4-segment-pooling-pilot-implementation.md`.
Motivating analysis: the 2026-11-14 novelty assessment of the author's Paper 4
idea, summarised in §2.

## 1. Decision and scope

On 2026-11-14 the author proposed comparing two ways of fitting a model to one
housing stock: one model for the whole stock, or one model for each segment
defined by input fields. The comparison covers Ridge, Random Forest, XGBoost and
CatBoost and asks why the two approaches differ. The novelty assessment of the
same day found the plain comparison well studied under other names (§2.1). It
recommended a study of mechanism and decision instead, which the author
accepted, asking for this registration and a pilot plan.

Paper 4 asks how much a segment of a housing stock should borrow from the rest
of the stock when a model predicts SAP and EI. It has four research questions:

- **RQ1, accuracy.** For each model family, is one model per segment more or
  less accurate than one model for the whole stock, overall and within each
  segment?
- **RQ2, mechanism.** How much of the difference comes from tuning, from the
  smaller quantity of data, from the relevance of the segment's own data, from
  the segment's share of the training loss and from encoding?
- **RQ3, borrowing.** What weight should other segments' data receive when a
  segment's model is fitted, and how does that weight depend on segment size
  and model family?
- **RQ4, rule.** Can quantities known before evaluation predict whether
  segmenting helps, on held-out cities and on never-read dwellings?

Paper 4 is a new programme of point-model training on the registered prepared
data. It is outside WP1–WP5. It changes no artefact, ledger, model, selector,
gate or claim of Papers 1–3, and it evaluates point predictions only.

## 2. Positioning and disclosure

### 2.1 Prior work

The choice between one global model and one model per segment has been studied
under several names:

- global versus local models for groups of time series (Montero-Manso and
  Hyndman 2021; Hewamalage, Bergmeir and Bandara 2022);
- regional versus single-basin hydrological models (Kratzert et al. 2019);
- scorecard segmentation in credit scoring (Bijak and Thomas 2012);
- housing submarkets in hedonic prediction (Bourassa, Hoesli and Peng 2003);
- merging versus ensembling in multi-study learning (Guan, Parmigiani and
  Patil, arXiv 2019; Ramchandran and Mukherjee 2026);
- learning from multiple sources (Crammer, Kearns and Wortman 2008; Ben-David et
  al. 2010);
- stratified and model-based partitioned models (Tuck, Barratt and Boyd 2021;
  Zeileis, Hothorn and Hornik 2008);
- decoupled and personalised models (Dwork et al. 2018; Suriyakumar, Ghassemi
  and Ustun 2023);
- data pooling (Gupta and Kallus 2022);
- cluster-then-predict benchmarks (Hambauer et al. 2025).

These studies agree that the outcome depends on between-segment heterogeneity,
on the data available per segment and on model flexibility. Building-stock
practice is split. Some register-scale models fit one model over all dwellings,
while urban building energy modelling segments the stock into archetypes by type
and age. A web search on 2026-11-14 found no controlled comparison for EPC data
that decomposes the difference. A systematic database search is part of the
pilot plan.

### 2.2 What the study adds

1. One pooling weight connects segmented, partially pooled and global fitting
   for five model families.
2. The net difference between segmented and global fitting is decomposed
   exactly into tuning, quantity and specialisation terms. Loss share and
   encoding are estimated as separate contrasts.
3. A rule computed before evaluation predicts whether segmenting helps. It is
   tested on held-out cities and prospectively on never-read dwellings.
4. The evidence comes from six English housing stocks of contrasting
   composition.

### 2.3 What was known when this registration was drafted

- The published WP5 and Paper 1–3 aggregates, including the per-family
  Westminster development MAEs and Paper 2's finding that year-recorded
  certificates fail under transfer. Scheme F (§5) was chosen with that
  knowledge and is secondary.
- Stored descriptor shares by property type for the six cities (Paper 1
  study-area and Paper 2 figure sources), which contain no outcome.
- A label-free count of the never-read pool, computed on 2026-11-14 from split
  manifests and access manifests only (§3.3).

No Paper 4 outcome has been read.

## 3. Data, prior access and roles

### 3.1 Sources and features

- **Westminster:** the canonical
  `outputs/prepared_data/building_grouped_v1/{train,val,test}_set.xlsx`. WP5
  verified that it is scientifically identical to the multicity copy (ordered
  17-feature frames and the shared upstream split manifest).
- **External cities:**
  `outputs/prepared_data/multicity_building_grouped_v1/<city>/{train,val,test}_set.xlsx`
  for Bristol (E06000023), Manchester (E08000003), Liverpool (E08000012),
  Birmingham (E08000025) and Solihull (E08000029).
- **Inputs:** `MODEL_FEATURES` only (5 categorical, 4 numerical and 8
  description fields).
- **Targets:** SAP (primary) and EI (secondary), as independent tasks.
- **Access:** workbooks are read through feature-only loaders until a stage
  authorises an outcome role (§10).

### 3.2 Prior outcome access

| Rows | Earlier outcome use | Paper 4 role |
| --- | --- | --- |
| Westminster train and validation partitions | fitting, tuning and calibration roles in WP1–WP5 | development pool |
| Westminster test partition | WP5 final evaluation; Paper 1 band and engine diagnostics | secondary confirmation |
| External test partitions | WP5 zero-shot and few-shot evaluation | not used |
| External groups of the WP5 few-shot manifest | WP5 budget labels | not used |
| External groups of Paper 2 Part B sets C and D | Paper 2 confirmation and directed labels | not used |
| Other external train and validation groups | none in any analysis stage | never-read pool |

Every row's score entered the preparation stage's validity checks and
band-balanced partition allocation before any model was fitted. Here, as in the
2026-10-09 amendment, "never read" refers to analysis stages.

### 3.3 Never-read pool

For each external city, the never-read pool holds every train or validation
dwelling whose building group contains no row of:

- `outputs/uncertainty_aware_v1/final_evaluation/protocol/fewshot_manifest.csv`
  (any budget or role);
- `outputs/paper2_seam_20261009/prepare/<city>/confirmation_registry.csv`;
- `outputs/paper2_seam_20261009/prepare/<city>/directed_manifest.csv`.

Label-free counts of 2026-11-14:

| City | Pool dwellings | Pool building groups |
| --- | ---: | ---: |
| Bristol | 104,450 | 81,757 |
| Manchester | 147,413 | 103,844 |
| Liverpool | 133,119 | 103,045 |
| Birmingham | 272,662 | 213,495 |
| Solihull | 32,626 | 28,889 |

The preflight recomputes these counts from hash-checked manifests and stops if
any differs.

### 3.4 Confirmation sets

- **External city c.** The confirmation set Q_c is drawn from the never-read pool,
  with the train and validation partitions taken together:
  - building groups are ordered by
    `SHA256(20261114|paper4_pooling|<city_code>|confirmation|<building_group_key>)`
    and then by key;
  - groups are selected with the WP5 closest-greedy rule
    (`paper2_seam_repair.nested_closest_greedy`);
  - the target is min(10,000, floor(0.15 × pool dwellings)) dwellings. This
    gives 10,000 in Bristol, Manchester, Liverpool and Birmingham, and 4,893 in
    Solihull.
- **Westminster.** No Westminster dwelling is unread. The canonical test
  partition (15,512 dwellings in 5,989 building groups) is a secondary
  confirmation set. Its outcomes were read for the WP models but never for any
  Paper 4 arm. It is reported separately and never pooled into the primary
  statistics.
- **Timing.** Every Q_c is fixed, hashed and recorded before any Paper 4 outcome
  is read.

### 3.5 Development pools

- **Westminster:** the development pool is the canonical train and validation
  partitions together (87,902 dwellings).
- **External city c:** D_c is the never-read pool minus Q_c, capped at 87,902
  dwellings, Westminster's development pool size. The cap is applied with the
  closest-greedy rule over groups ordered by
  `SHA256(20261114|paper4_pooling|<city_code>|development|<building_group_key>)`.
  This gives about 87,902 dwellings in Bristol, Manchester, Liverpool and
  Birmingham, and about 27,733 in Solihull, where the cap does not bind.
- **Why the cap.** It equalises the quantity of data across five cities, so
  stock composition rather than stock size distinguishes them. The data-size
  analysis (§11) varies quantity on purpose.
- **Reserve.** Never-read dwellings outside D_c and Q_c remain unread. There
  are about 266,000 of them, most in Birmingham.

### 3.6 Folds and development rows

Within each development pool, every building group receives:

- a fold, `int(SHA256(20261114|paper4_pooling|<city_code>|fold|<key>), 16) mod 3`;
- a tuning flag, set when
  `int(SHA256(20261114|paper4_pooling|<city_code>|tuning|<key>), 16) mod 100 < 15`.

**Development stage.** In fold k, the evaluation rows are the dwellings of fold
k. Among the remaining dwellings, flagged groups provide the development rows,
used for grid selection and early stopping. Unflagged groups provide the
fitting rows, used for preprocessing and model fitting.

**Final fits (§10).** The fitting rows are every unflagged dwelling of the
development pool, and the development rows every flagged one.

Every arm of a city, target and fold uses the same rows, so comparisons are
paired dwelling by dwelling.

## 4. Model families and training protocol

### Families

- Primary: Ridge, Random Forest, XGBoost and CatBoost.
- Secondary: LightGBM. It was added under the analysis the author accepted on
  2026-11-14, is reported throughout and enters no hypothesis criterion.
- The Multimodal model is excluded.

**Frozen protocol.** Each family keeps its frozen adapter's preprocessing
(`modeling/traditional.py`, `preprocessing.py`) and grid
(`protocol.TRADITIONAL_GRIDS`). It also keeps learning rate 0.05, the
2,000-round limit, early-stopping patience of 50 rounds, seed 42 and
operational clipping to [1, 100]. The frozen modules are not edited; Paper 4
subclasses the adapters.

### Weighted extension

- The fitting loss weights each row. Ridge, Random Forest, XGBoost and LightGBM
  take `sample_weight`; CatBoost takes `Pool` weights.
- Preprocessing is fitted, without weights, on the arm's fitting rows with
  positive weight.
- Grid selection and early stopping use the unweighted MAE of operational
  predictions on the arm's development rows.

### Reproduction requirement

- With unit weights, the weighted path is fitted on the WP1 Westminster train
  partition, with the validation rows of the `model_knn_development` role as
  development rows, as in WP1.
- For all five families and both targets, it must reproduce, within 1e-9:
  - the stored WP1 selected parameters;
  - `outputs/uncertainty_aware_v1/models/<family>/<target>/validation_predictions.csv`;
  - the stored WP5 Westminster test predictions,
    `outputs/uncertainty_aware_v1/final_evaluation/point_predictions/E09000033_Westminster/test/<family>/<target>/predictions.csv`.
- Test predictions are compared without reading any test outcome.

### Device

- CPU for every family, as in WP1.
- XGBoost and CatBoost may move to the GPU only if all three conditions hold:
  1. the reproduce stage passed on CPU;
  2. two repeated GPU fits of the same arm give bit-identical predictions;
  3. the pilot projects more than 14 days of CPU time.
- The device of each family is then fixed for every arm and stage, and
  recorded.

## 5. Segmentation schemes

| Code | Status | Segment of a dwelling |
| --- | --- | --- |
| T | primary | `PROPERTY_TYPE` level, whitespace stripped |
| A | secondary | construction period from `CONSTRUCTION_AGE_BAND` by `paper1_study_area.age_period` (six periods; four-digit years mapped by year) |
| TA | secondary | T × A |
| F | secondary | `year_recorded` when the `CONSTRUCTION_AGE_BAND` level is digits only, otherwise `not_year_recorded` (`paper2_seam_repair.stratum_of`) |
| K | exploratory | k-means cluster (k = 8, 10 initialisations, seed 42) of the 32-component truncated SVD (seed 42) of the Ridge preprocessor output, fitted on the fold's fitting rows; other rows join the nearest centre |
| L | exploratory | leaf of a regression tree (at most 8 leaves, at least 2,000 fitting rows per leaf, seed 42) fitted to the target on the fold's fitting rows from ordinal-encoded categorical fields and median-imputed numerical fields; other rows follow the tree |

### Modelled segments and fallback

- Schemes T, A, TA and F: a segment is modelled in a city when its development
  pool holds at least 2,000 of the segment's dwellings in at least 300 building
  groups. This is decided label-free at preflight.
- A construction-age level that maps to no period is never modelled.
- Schemes K and L: a cluster or leaf is modelled in a fold when it holds at
  least 1,000 fitting rows and 150 development rows.

**Fallback dwellings.** Dwellings outside modelled segments receive G's
prediction in every arm of the scheme. They count in scheme-level all-dwelling
values but in no segment cell, and their shares are reported.

**Scheme L.** L is the only segmentation defined with outcomes, here
training-fold targets. It is exploratory and never feeds the rule (§7.5).

## 6. Arms

### 6.1 Definitions

Each arm is fitted for a scheme S, modelled segment s, city c, family f, target
t and fold, or as a final fit.

| Arm | Fitting rows and weights | Development rows | Role |
| --- | --- | --- | --- |
| G | all fitting rows, weight 1 | all development rows | global model, shared by all schemes |
| P_0 | fitting rows in s only | development rows in s | segment model |
| P_w, w ∈ {0.1, 0.25, 0.5, 1} | all fitting rows; weight 1 in s and w elsewhere | development rows in s | partial pooling |
| N | a building-group subset of all fitting rows with as many rows as s has | development rows in s | equal quantity at the stock's composition |
| B | all fitting rows, weighted inversely to the fitting rows of their segment (fallback rows forming one segment), normalised to mean 1 | all development rows | loss share |
| E | fitting rows in s only, with preprocessing fitted on all fitting rows | development rows in s | encoding (one-hot families only) |

**N's subset.** Groups are ordered by
`SHA256(20261114|paper4_pooling|<city_code>|<scheme>|<segment>|<fold>|size|<key>)`
and then by key. The closest-greedy rule selects them towards the fitting-row
count of s.

**Whole-stock models.** A scheme's segmented model uses P_0 in modelled segments
and G elsewhere. Its P_w, N and E models are assembled the same way.

**P_1 without refitting.** Ridge and Random Forest have no early stopping, so
their P_1 is obtained by re-selecting among G's fitted grid candidates on the
development rows in s. This is identical to refitting.

### 6.2 Arms by scheme

| Scheme | Arms |
| --- | --- |
| T | G, P_0, P_0.1, P_0.25, P_0.5, P_1, N, B, E |
| A | G, P_0, P_0.25, P_1, N, B |
| TA, F | G, P_0, P_1, N |
| K, L (exploratory) | G, P_0, P_1, N |

## 7. Quantities

### 7.1 Accuracy

Accuracy is reported for every city, target, family, scheme, arm and segment.
It is also reported for each scheme over all of a city's dwellings.

- **Measures:** dwellings, building groups, MAE (primary), RMSE, R², and the
  serious-error rate (absolute error above 5). All are computed on operational
  predictions.
- **Development stage:** out-of-fold predictions on the development pool.
- **Confirmation stage:** predictions of the final fits on Q_c, and separately
  on the Westminster test partition.
- **Pools:** a six-city development pool and a five-city confirmation pool,
  each weighted by dwellings.

### 7.2 Decomposition

For each modelled segment, on its evaluation rows:

```text
net            = MAE(P_0) - MAE(G)
               = [MAE(P_1) - MAE(G)]     tuning
               + [MAE(N)   - MAE(P_1)]   quantity
               + [MAE(P_0) - MAE(N)]     specialisation
```

- **Identity check:** the identity is checked to 1e-9 in every cell.
- **Pooled terms:** dwelling-weighted averages over modelled-segment dwellings.
- **Loss share:** MAE(B) - MAE(G), a separate contrast.
- **Encoding:** MAE(P_0) - MAE(E), a separate contrast for the one-hot families
  only.

### 7.3 Pooling curve

- **Curve.** For each segment of T (w ∈ {0, 0.1, 0.25, 0.5, 1}) and A
  (w ∈ {0, 0.25, 1}), the curve is the development-stage, out-of-fold MAE
  against w.
- **Chosen weight.** w*_s is the weight with the lowest such MAE; ties go to
  the larger w.
- **Confirmation.** The final fit of arm P_{w*_s} provides segment s's
  partially pooled prediction. w*_s is frozen before unsealing.

### 7.4 Segment features

Each feature is computed from fitting and development rows only. For
development cells, features are averaged over the three folds; for
confirmation cells, they come from the final fits.

- **Size:** log n_s, where n_s is the segment's fitting rows.
- **Share:** n_s divided by the fitting rows of the city.
- **Input divergence D_s:** the AUC of an L2 logistic regression (C = 1)
  separating s from the other fitting rows. Its inputs are the Ridge
  preprocessor output of every model field except those defining the scheme,
  with 2-fold building-group cross-fitting. No outcome is used.
- **Relative bias |b_s|:** the absolute mean signed residual of G on the
  development rows in s, divided by G's MAE on all development rows.

### 7.5 Decision rule

- **Model.** For each target, an L2 logistic regression (C = 1) on the
  standardised features of §7.4, plus family indicators.
- **Response.** Whether segmenting helps: net < 0.
- **Training cells.** Development cells of schemes T, A, TA and F in all six
  cities, for the primary families.
- **Generalisation.** A leave-one-city-out AUC on development cells is
  reported.
- **Freeze.** The rule fitted on all development cells is frozen, with its
  hash, before the final fits.

## 8. Hypotheses and criteria

### Evaluation basis

- Primary: scheme T, SAP and the five-city confirmation pool. Pooled values
  average over dwellings in modelled segments; all-dwelling values are reported
  beside them.
- Secondary: EI, under the same criteria.
- Supporting evidence for every hypothesis: development-stage and Westminster
  results.

**Thresholds.** The smallest effect of interest is δ = 0.05 score points,
1.2–1.4% of the WP Westminster development MAEs (3.55–4.16 SAP). Every
hypothesis is reported as met or not met, per family where stated.

### Hypotheses

- **H1, Ridge gains.** Ridge's pooled net difference has a point estimate below
  −δ and an upper 95% bound below 0.
- **H2, no material gain for trees.** For each of Random Forest, XGBoost and
  CatBoost, the pooled net difference has a lower 95% bound above −δ.
- **H3, mechanism.** Two conditions:
  - for each primary family, the pooled specialisation term has an upper 95%
    bound below 0;
  - for each tree family, the pooled quantity term has a lower 95% bound
    above 0.
- **H4, safe partial pooling.** For each primary family, the pooled
  MAE(P_{w*}) − min(MAE(P_0), MAE(G)) has an upper 95% bound below δ.
- **H5, borrowing falls with size.** For each primary family, the Spearman
  correlation between w*_s and log n_s across the T and A development cells of
  the six cities (SAP) has a 97.5th bootstrap percentile below 0.
- **H6, prospective rule.** The frozen SAP rule's AUC on the five-city
  confirmation cells of schemes T, A, TA and F (primary families) has a 2.5th
  bootstrap percentile above 0.5.

### Registered secondary contrasts (no verdict)

- the tuning term;
- B − G in segments holding less than 15% of a city's fitting rows;
- E − P_0;
- CatBoost's net difference minus XGBoost's, for the conjecture that CatBoost's
  symmetric trees gain more from segmentation;
- every A, TA and F result;
- LightGBM;
- Westminster.

## 9. Inference

- **Bootstrap.** Building groups are resampled within city, with 1,000
  replicates and seed 42. Pooled statistics, differences, w*, Spearman
  correlations and AUCs are recomputed in each replicate on the same resampled
  groups, as in the 2026-10-09 amendment. Intervals are percentile intervals.
- **Development estimates** condition on the fitted fold models. Refitting
  variance between folds is not included, and this is stated.
- **Confirmatory family.** H1–H6 form the confirmatory family, with criteria
  fixed here. Everything else is descriptive.

## 10. Order of operations and outcome access

0. **preflight** (outcome-blind):
   - registries and the Westminster identity check;
   - pools recomputed and matched to §3.3;
   - Q_c, D_c, folds and tuning flags;
   - T, A, TA and F memberships, and the modelled segments;
   - the access plan;
   - synthetic tests of the weighted path;
   - manifests with SHA-256.

   Every loader refuses an outcome column.
1. **reproduce** (reads SAP and EI of Westminster's train and validation
   partitions, which were the WP1 training data): the requirement of §4. Failure
   stops the study until an amendment registers a remedy.
2. **pilot** (reads SAP of the development pools of Westminster and Solihull):
   the companion plan. It writes a pilot report without hypothesis verdicts.
3. **author gate**:
   - The author records go, amend or stop, with reasons. An amendment states
     what the pilot showed.
   - The decision to proceed may consider pilot effect sizes. The pilot results
     and the decision are reported in the SI of any resulting paper.
   - Pilot computations are reused in step 4 only when code and inputs are
     unchanged by hash.
4. **develop** (reads SAP and EI of every development pool): every registered
   arm and scheme in the development folds, plus:
   - segment features and w*;
   - the leave-one-city-out rule evaluation;
   - the exploratory analyses of §11.
5. **rule**: fit and freeze the rule and the table of w*_s, with hashes.
6. **final** (no new outcome read):
   - every arm of T, A, TA and F is refitted on its whole development pool;
   - predictions are made on Q_c and on the Westminster test partition;
   - features are computed for the confirmation cells.
7. **freeze**: hashes of code, inputs, rule, w* table and every confirmation
   prediction. The confirmation loader refuses to run unless the freeze
   verifies.
8. **unseal**: read the outcomes of Q_c (five cities) and of the Westminster
   test partition once.
9. **evaluate**: the registered metrics, H1–H6 and the bootstrap.

**Ledger.** Every outcome read is logged in the study's hash-chained ledger,
`outputs/paper4_segment_pooling_20261114/access_ledger.json`.

**Defects.** If a defect is found after unsealing, the namespace is preserved,
the defect is documented in an amendment and the corrected run is reported as
such.

## 11. Exploratory analyses

These analyses run in the development stage only. They have no confirmation
step and no verdict, and they come last in the compute queue.

- **X1, data size.**
  - Scope: scheme T, arms G, P_0 and P_0.25, both targets, primary families.
  - Subsets: nested building-group subsets of each fold's fitting rows, at 1/8,
    1/4 and 1/2. Groups are ordered by
    `SHA256(20261114|paper4_pooling|<city_code>|size_level|<key>)`.
  - Development rows are unchanged.
  - Output: the net difference against the number of fitting rows.
- **X2, learned and clustered segments.** Schemes K and L, with arms G, P_0,
  P_1 and N.
- **X3, city pooling.**
  - Segments are cities. Each city contributes at most 20,000 dwellings of its
    development pool, with groups ordered by
    `SHA256(20261114|paper4_pooling|<city_code>|city_pool|<key>)`. Folds and
    flags are unchanged.
  - Arms: G pools all six cities, P_0 uses the city alone, and P_0.25 and N are
    as in §6.
  - Scope: both targets and the primary families.
  - Cities are pooled only after their building-grouped splits.

## 12. Reporting rules

- Report every registered quantity: all families, schemes, segments, arms,
  cities, targets and stages. No cell is dropped after inspection.
- Report H1–H6 as met or not met, per family where stated.
- Show segment cells beside pooled values, with fallback shares.
- Label the Westminster test partition as previously read, pilot results as
  pilot, §11 as exploratory and scheme L as outcome-defined.
- Describe weighted pooling, stratified fitting and partial pooling as
  established techniques. Claim no new algorithm.
- Limit claims to the registered EPC data of six English local authorities and
  to these model families. Make no claim about intervals, the gate or
  explanations.

## 13. Implementation, compute and lineage

### Code, outputs and tests

- `src/property_energy/modeling/paper4_design.py`: pools, allocation, folds,
  flags and segments.
- `src/property_energy/modeling/paper4_training.py`: weighted adapter
  subclasses, arm builders and the fit cache.
- `src/property_energy/modeling/paper4_analysis.py`: metrics, decomposition,
  w*, features, rule and bootstrap.
- `src/property_energy/modeling/paper4_runner.py`: stages, the role-authorised
  outcome loader, the ledger and the freeze.
- `scripts/run_paper4_segment_pooling.py`: stages `preflight`, `reproduce`,
  `pilot`, `develop`, `rule`, `final`, `freeze` and `evaluate`.
- Reused: `paper2_seam_repair.nested_closest_greedy`,
  `paper2_seam_repair.stratum_of`, `paper1_study_area.age_period`, and the
  frozen adapters and preprocessors.

**Outputs.** Everything goes under `outputs/paper4_segment_pooling_20261114/`:

- manifests with the SHA-256 of every source, input and output;
- a content-addressed fit cache, so that interrupted runs resume;
- a per-fit record of family, arm, row hashes, selected parameters, best
  iteration, device, library versions and seconds.

**Tests.** `tests/test_modeling_paper4_design.py`,
`tests/test_modeling_paper4_training.py`,
`tests/test_modeling_paper4_analysis.py` and
`tests/test_modeling_paper4_runner.py`. The full suite runs before every stage
that reads outcomes and before completion.

### Compute projection

- Basis: the WP1 full-grid fit times on the 72,390 Westminster training rows
  (SAP): Ridge 2 s, Random Forest 429 s, XGBoost 69 s, CatBoost 525 s and
  LightGBM 11 s.
- CPU projection: about 10 days for the registered development stage, 5 for
  the final fits and 5 for §11.
- GPU boosting would roughly halve this, leaving Random Forest dominant.
- The pilot measures the actual figures.

**Scale-down order.** It is triggered by timing only, when the measured
projection exceeds 21 days. Items are dropped in this order:

1. X3;
2. X2;
3. X1;
4. A's P_0.25 arm;
5. TA's P_1 and N arms.

The T arms and the inputs of H1–H6 are never dropped.

## 14. What this registration does not authorise

- any change to WP1–WP5 artefacts, ledgers or models, or to the frozen
  modules;
- outcome reads outside the development pools, Q_c and the Westminster test
  partition. This excludes the external test partitions, the WP5 few-shot
  groups, Paper 2's sets C and D, and the never-read reserve;
- inputs outside `MODEL_FEATURES`;
- segments built from addresses, postcodes, UPRN, GIS fields, ratings, grades
  or costs. Scheme L's use of training-fold targets is the only outcome-defined
  segmentation;
- the Multimodal model;
- interval, conformal, selector, gate or explanation computations;
- new cities;
- hypotheses or cells added or dropped after unsealing;
- manuscript changes, which need a separate writing decision.

## 15. Decisions for the author before approval

Defaults are in brackets.

1. LightGBM as a secondary family [included].
2. Westminster test partition as a secondary confirmation set, outside the
   primary statistics [yes].
3. Development pool cap [87,902, Westminster's development pool].
4. Smallest effect of interest δ [0.05 score points].
5. Exploratory analyses X1–X3 [included, last in the queue].
6. Primary scheme [T, property type].

## 16. Author's gate decision (§10 step 3), 2026-11-15

**Decision.** Go, recorded before any development-stage read.

- The registered scope is unchanged: every arm, scheme, family, target, hypothesis,
  tolerance and exploratory analysis of §§4–11.
- The §13 scale-down is not triggered.
- The decision authorises steps 4–9 of §10: develop, rule, final, freeze, the
  one-time unsealing and evaluate. Each step keeps the preconditions of §10.

**What the pilot showed** (`outputs/paper4_segment_pooling_20261114/pilot/pilot_report.md`)

- C1–C4 are met.
- C2: 16.7 projected CPU days, with nothing dropped.
- C3: the widest Westminster scheme T interval of P_0 − G is 0.028.
- C4: fallback shares are 0.04% in Westminster and 8.66% in Solihull.
- Descriptive pattern, without verdicts: segmenting helped Ridge (Westminster T
  P_0 − G −0.055). It slightly worsened the tree families (+0.011 to +0.050),
  because the quantity loss exceeded the specialisation gain. The best pooling
  weight was interior in 18 of the 20 tree cells of scheme T.

**Reasons**

- The pilot met its feasibility and precision criteria.
- The author chose King's CREATE HPC for every family because the laptop's capacity
  is limited.

**Execution amendment: where the fits run**

- Plan: `docs/superpowers/plans/2026-11-15-paper4-hpc-execution-plan.md`.
- Every development, final and exploratory fit runs on CPU nodes of the cluster's
  `cpu` partition, restricted to zen2 nodes (AMD EPYC 7702). Each fit gets 16 cores.
  - The device remains the CPU (§4).
  - The library versions and the training code equal the laptop's. Cache keys are
    therefore identical across the two machines.
- The laptop alone reads outcomes and writes the ledger, arm indexes, rule, freeze
  and evaluation. The cluster receives the code, outcome-free preflight frames and
  outcome extracts that were already read and ledgered.
- All fits of a family come from the cluster, including the pilot cells, which are
  refitted there. Cluster fits go to a separate cache, `cache_hpc/`. The laptop
  pilot fits remain the pilot's record and are not reused. §10 step 3 permits this.

**Reproduction on the cluster** (plan §7, `hpc_check/comparison.json`)

- The registered reproduce stage passed on the laptop (§4). Repeated on the
  cluster, it gives:
  - Random Forest, LightGBM and CatBoost reproduce WP1 within 1e-9. CatBoost and
    LightGBM are bit-identical to the laptop.
  - Ridge does not reproduce WP1; it differs by up to 0.1 points. Its sparse
    conjugate-gradient solver, with tolerance 1e-4, runs on OpenBLAS on the cluster
    and on MKL on the laptop.
  - XGBoost does not reproduce WP1, and it selects a different grid candidate. Its
    `subsample` and `colsample_bytree` draws come from C++ standard-library
    distributions, which differ between MSVC and libstdc++.
- Two zen2 nodes gave the same predictions: bit-identical except for Random
  Forest's thread-order sums, which differ within 5.7e-14.
- Later on 2026-11-15 a zen3 node (AMD EPYC, AVX2) agreed with both zen2 runs in the
  same way: 10/10, with Random Forest within 7.1e-14. Jobs may therefore use zen2 or
  zen3 nodes.
- The author accepts that the cluster's Ridge and XGBoost global models are
  numerically different realisations of the WP1 protocol rather than the WP1
  models. Every contrast is formed within one family on one platform. The SI states
  this, with these figures and reasons.
