# Data guide

All paths below are relative to [data/](../data). CSV files use UTF-8 and have a header. Empty numerical cells indicate results that do not apply or are unavailable. The [checksums](../data/SHA256SUMS) cover all distributed data files. No individual housing records or forecasts are included.

## Aggregate results

The [supplementary folder](../data/supplementary) contains 23 CSV files. Additional results for the pilot and six-city study are in their own directories. The [table index](tables.md) links Table 1 and Tables S1–S55 to their LaTeX sources. The four files beginning with `sharing_` report subsequent analyses. Their column names match those used in the analysis code.

| File | Unit and use |
|---|---|
| [sharing_authority_differences.csv](../data/supplementary/sharing_authority_differences.csv) | 315 authorities with a local model. Local and shared MAE, coverage counts, differences and paired intervals for CatBoost and Ridge. See Figure 5 and Tables S16 and S29. |
| [sharing_authority_donors.csv](../data/supplementary/sharing_authority_donors.csv) | 318 targets × 2 model families. Donor rules, errors, coverage counts, summaries across donors and the lowest error in hindsight. Local comparisons are empty where the target has no local model. See Figure 4 and Tables S14–S15. |
| [sharing_authority_pools.csv](../data/supplementary/sharing_authority_pools.csv) | 315 authorities × 2 families. MAE by random national pool size, the comparison at equal size, the break-even status and the exchange rate. See Figures 5–6 and Tables S24–S25, S27–S28 and S30–S31. |
| [sharing_contrasts.csv](../data/supplementary/sharing_contrasts.csv) | 432 comparisons indexed by set, family, contrast, capacity and SAP threshold. Includes S1–S3 with paired intervals and the eight authorities reported separately. See Table 1 and Tables S20–S21. |
| `national_authorities.csv`, `national_authority_differences.csv` | Cohort sizes, eligibility, earlier use of ratings and paired contrasts by authority. See Tables S2 and S6. The `authority` field is the ONS district code. |
| `national_screening_by_authority.csv`, `national_contrasts.csv`, `national_accuracy.csv` | Counts by authority, paired comparisons and errors by analysis set and model. See Figure 3, Figure S1, Table 1 and Tables S4–S5, S8 and S10. |
| `national_strata.csv`, `national_rule_ranking.csv` | Coverage by housing group or geography and transfer of the six-city rule. See Figure 8 and Tables S12–S13. |
| `national_urban_rural.csv`, `national_authority_rural_urban.csv` | Urban and rural comparison and classification. See Table S9. |
| `national_list_turnover.csv`, `national_authority_list_turnover.csv` | Pooled and authority-level review-list comparisons. See Table S7. |
| `cells.csv`, `segment_cells.csv`, `decomposition.csv` | Six-city performance and error components by city, model, rating, scheme and segment. See Tables S49–S50 and Figures S7–S8. |
| `pooled_terms.csv`, `pooled_accuracy.csv` | Six-city pooled contrasts, intervals and predictive performance. See Figure 7, Figures S3–S6 and Tables S38–S42. |
| `h5_cells.csv`, `h6_cells.csv`, `within_family_auc.csv` | Weight versus training size, rule scores, observed benefit of separation and subsequent within-family AUC. See Tables S45–S48. |

The six housing-group results for CatBoost can be recovered from [segment_cells.csv](../data/supplementary/segment_cells.csv). Select SAP, exclude Westminster and retain the rows for maisonettes (scheme T, `Maisonette`) and homes built before 1900 (scheme A, `Before 1900`).

## Reading the national results

The test set has 372,903 homes in 318 authorities. Eight authorities were studied earlier and are reported separately, leaving 342,058 homes in 310 authorities. The three with fewer than 1,000 development homes have no local model. The 307 matched authorities have 341,741 test homes. In Figure 8 the earlier rating and shared model cover 310 authorities, and the local models cover 307.

| Code or suffix | Meaning |
|---|---|
| `carry_sap` | Earlier SAP rating carried forward |
| `global` | The local whole-stock model for one authority |
| `partial`, `separate` | Locally selected housing-type weights and separate fits by type |
| `donor_nearest`, `donor_region`, `donor_largest` | A model used unchanged from the most similar stock, the largest donor in the region or the largest available donor overall |
| `shared` | A single model trained across all 318 authorities |
| `pooled_without` | A pool excluding the target’s entire fold of authorities from both fitting and tuning |
| `regional` | A model trained within one English region or Wales |

- **Coverage** is `100 × sum(found) / sum(low_total)` across eligible authorities. In the newer files `listed_low` counts later low-rated homes on the list and `later_low` counts them in the test set. The fields `nominated` and `places` count review places. The primary setting is 10% capacity and later SAP below 55.
- **Tests and comparisons** use 307 authorities for N1, 158 for N2 and 181 for N3. S1–S3 are subsequent comparisons with criteria fixed before the additional fits. Filter `sharing_contrasts.csv` to `set = 307 authorities`, `family = catboost`, `capacity_percent = 10` and `sap_below = 55` and select contrasts S1–S3 for the lower part of Table 1.
- **Two comparisons identify 729 additional homes.** In Table S21, the shared model and the pooled model excluding the target’s group each identify 8,899 homes against 8,170 for the local models. The paired 95% intervals for the differences are 622 to 824 and 621 to 824, respectively. Use the row with `first = catboost_shared` and `second = catboost_global` for the shared model.
- **Error** is measured in rating points. To combine MAE across authorities, weight by the number of test homes. SAP measures energy cost performance and EI measures environmental impact under standardised conditions.
- **Differences** in the contrast files are first minus second. The authority differences file uses shared minus local MAE. The pool decomposition uses local minus shared MAE. The signs matter when interpreting an advantage.
- **Intervals** for paired differences use 1,000 resamples of whole building groups within authorities. A difference between endpoints of two separate intervals does not recover the paired interval.
- **Limits** apply to sample sizes and donor selection. Break-even estimates interpolate between random national pool sizes. The best donor and best mixing weight chosen with later ratings give retrospective bounds.

## Other inputs and aggregate tables

| Directory | Contents |
|---|---|
| [national/sharing/design](../data/national/sharing/design) | Four design tables give authority totals, fold assignments, nested pool sizes and the distribution of housing types by construction period. |
| [national/sharing](../data/national/sharing) | `a1_*` to `a4_*` summarise variation across authorities, rare groups, review capacity, fitting time and mixtures. The `b_*` files summarise transfer, pool size, error decomposition and regional models. `summary.json` records S1–S3. Four source tables appear under the `sharing_` names above. |
| [figures](../data/figures) | Plot inputs for Figures 2–8 and S1–S9. Letter suffixes identify panels. Figures S5 and S6 show partial pooling for SAP and EI. Figures S7 and S8 show where separate models help for SAP and EI. Figure 4 uses summaries across combinations of target and donor. |
| [manuscript_tables](../data/manuscript_tables) | The [56 LaTeX inputs](tables.md) include `tables/national_tests_v5.tex` for Table 1 and `tables/arms.tex` for Table S36. The other 54 are in `si_tables/`, including 19 `obs_*` files for S14–S32. |
| [six_city](../data/six_city) | Hypotheses, rule coefficients, weights and aggregate development, evaluation and exploratory results. G denotes a whole-stock fit, P₀ a separate fit and P with a selected weight a partially pooled fit. T groups by housing type and A by construction period. Five cities form the primary test pool, with Westminster reported separately. `final_fit_cost.csv` records only the final tuning grids for the five cities. It excludes the earlier work to select weights and is retained as a historical aggregate. |
| [national](../data/national) | National inventory, record counts and the evaluation summary. |
| [pilot](../data/pilot) | Accuracy, screening, paired contrasts, rule results and evaluation summary for the two-authority pilot in Table S11. |
| [geography](../data/geography) | ONS boundaries and classification with sources and licence records. The coordinates use British National Grid (EPSG:27700). |

