# Data guide

All paths below are relative to `data/`. The CSVs are UTF-8 with a header row. Empty numerical cells denote inapplicable or unavailable results. The original column names are retained for comparison with the released study outputs. [SHA-256 file checksums](../data/SHA256SUMS)

| Supplementary Data in `supplementary/` | Unit and use |
|---|---|
| `national_authorities.csv`, `national_authority_differences.csv` | One row per authority. Cohort sizes, model eligibility, prior study status and paired contrasts. The `authority` field is the ONS district code. |
| `national_screening_by_authority.csv`, `national_contrasts.csv`, `national_accuracy.csv` | Review-list counts by authority, paired contrasts and predictive error by analysis set and model. Sources for Figure 3 and Table 1. |
| `national_strata.csv`, `national_rule_ranking.csv` | List coverage by housing group or geography and transfer of the six-city rule to authority–type cells. See Figure 7 and Tables S11–S12. |
| `national_urban_rural.csv`, `national_authority_rural_urban.csv` | Subsequent urban–rural comparison and its authority-level classification. See Table S9. |
| `national_list_turnover.csv`, `national_authority_list_turnover.csv` | Subsequent review-list comparison, pooled and by authority. See Table S7. |
| `cells.csv`, `segment_cells.csv`, `decomposition.csv` | Six-city performance and components of the error difference by city, model, assessment target, scheme and segment. |
| `pooled_terms.csv`, `pooled_accuracy.csv` | Pool-level contrasts with intervals and predictive performance. Sources for Figures 4–6 and Table 2. |
| `h5_cells.csv`, `h6_cells.csv`, `within_family_auc.csv` | Weight versus training size, rule scores and observed benefit of separation, and subsequent within-family AUC. |

## Reading the measures

- **Prediction error.** MAE is the mean absolute difference between the predicted and observed assessment, in score points. SAP is the energy cost rating and EI is the environmental impact rating.
- **Coverage.** In the national count tables, `found` is the number of later low-performing homes on the list, `low_total` is the number of such homes in the test set and `nominated` is the number of places. Coverage in percent is `100 × sum(found) / sum(low_total)` across eligible authorities. The primary capacity is 10% and the primary threshold is a later SAP score strictly below 55.
- **Eligibility.** The main matched comparison uses 307 authorities. In Figure 7b the earlier-assessment and shared-model series use 310 primary authorities, and the local series uses the 307 with a local model. The registered N2 and N3 contrasts use 158 and 181 authorities respectively.
- **Uncertainty.** Columns named `low/high`, `lo/hi` or `ci_low/ci_high` give the reported interval limits for the named contrast. Subtracting endpoints from two marginal intervals does not reproduce a paired interval.
- **Six-city comparisons.** G denotes the whole-stock model. P₀ fits a segment separately and P with a selected weight partially pools observations outside it. A negative value of P₀ minus G in MAE favours a separate fit. T groups by housing type and A by construction period. Five cities form the primary pool and Westminster is reported separately.

## Other tables and geographic inputs

| Directory | Contents |
|---|---|
| `figures/` | Plotted values for each quantitative figure, using the manuscript numbering. Figures 3 and 7 have panel-specific files. |
| `manuscript_tables/tables/`, `manuscript_tables/si_tables/` | The three main-text and 38 supplementary LaTeX table inputs used by the manuscript. |
| `six_city/` | Hypotheses, rule coefficients and selected weights, development and test aggregates, exploratory results and the subsequent threshold and fitting-time analyses. |
| `national/` | National preflight inventory, record totals and the frozen study's evaluation summary. |
| `pilot/` | Predictive accuracy, screening, paired contrasts, rule results and the evaluation summary from the two-authority pilot. |
| `geography/` | The ONS boundary geometry, classification and their source and licence records. The projected boundary coordinates are in British National Grid (EPSG:27700). |

