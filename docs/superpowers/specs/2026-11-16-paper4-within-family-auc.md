# Paper 4: within-family discrimination of the segmentation rule

Date: 2026-11-16

Status: requested and approved by the author after the one-time unsealing ("同意，预览通过，
按推荐加入组内AUC"). It is a descriptive analysis computed after the unsealing. It is fixed
here before any computation, carries no verdict and changes no registered result.

## Why

H6 pools the confirmation cells of four model families. The preview of Figure 6c shows that
the rule scores Ridge cells at 0.8–1.0 and tree cells below 0.6, so part of the pooled AUC
(0.880 SAP, 0.885 EI) comes from telling the families apart. The within-family AUC shows
whether the rule also ranks segments within one model family. Reviewers are likely to ask.

## Definition (fixed before computing)

- **Cells:** the H6 cells of each target, constructed exactly as `paper4_confirm.h6`
  constructs them:
  - five external authorities, the four primary families, schemes T, A, TA and F;
  - modelled segments, 392 cells per target.
- **Inputs per cell:**
  - the score of the rule fitted and frozen on 2026-11-15 (`rule/rule.json`), from the
    confirmation-cell features of the freeze;
  - the confirmation net, MAE(P_0) − MAE(G) over the cell's dwellings.
- **Estimate:** for each target and family, the number of cells, the share where separation
  helped (net < 0), and the AUC of the score against "helped".
- **Interval:** a 95% percentile interval from the registered bootstrap:
  - 1,000 replicates, seed 42, building groups resampled within city, the same resampled
    groups as the evaluation;
  - each cell's net is recomputed in every replicate;
  - replicates in which a family's cells are all one class are dropped, and their number is
    reported.
- **Check before writing:** the same computation over all four families must reproduce the
  stored pooled AUC and its 2.5th percentile in `evaluate/hypotheses.json` exactly. The
  analysis stops otherwise.

## Reporting

- The result goes in the Supplementary Information and the Results as a description computed
  after the unsealing, whatever its value.
- H6 stays as registered and evaluated.
- If the within-family AUCs are low, the text says the pooled AUC mainly reflects the
  difference between families.

## Boundaries

- No new outcome read: the unsealed outcomes come from the ledgered loader's cache, and the
  ledger stays at 29 events.
- No hashed Paper 4 module is edited.
- Outputs go to `outputs/paper4_segment_pooling_20261114/post_unsealing/`, with a README and a
  hash manifest.
