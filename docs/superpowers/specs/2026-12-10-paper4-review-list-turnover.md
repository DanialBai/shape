# Paper 4 review places that change between strategies

Status: approved by the author on 2026-12-10. Every definition
below was fixed before any quantity was computed. The analysis lies beyond registration §6 of
`2026-11-21-paper4-national-census-registration.md` and is reported as **computed after the
unsealing**, descriptively and without a criterion.

## Purpose

Paper 4 asks how a city should build its stock model: by housing type, from its whole stock, or
shared across authorities. The model decides which homes take a fixed number of review places. The
registered tests compare how many listed homes were later rated E to G. They do not say how far two
strategies fill the places with different homes. This analysis states that share, so that the
manuscript can report how much of the decision each training choice changes.

## Definitions

- Population: the eligible test homes of the registered analysis sets N1 (307 authorities), N2
  (158) and N3 (181), as stored in `freeze.json`.
- Strategies: the earlier rating carried forward, and the CatBoost local model, type weights,
  separate fits by type and shared model (the registered primary family).
- List: in authority *c* at capacity *k* per cent, the ⌊*k* *n_c* / 100⌋ test homes with the lowest
  forecast, ranked and tie-broken as registered (ascending forecast, then row order). This is the
  list of the frozen evaluation.
- Changed places between strategies *a* and *b*: the homes on the list of *a* that are absent from
  the list of *b*. Both lists have the same length in every authority, so the count is the same in
  either direction.
- Share: changed places summed over the authorities of a set, divided by the places summed over
  the same authorities, in per cent.
- Comparisons, fixed in advance:
  1. shared model against local model, in N1 and in N3;
  2. type weights against local model, in N2;
  3. separate fits by type against local model, in N2;
  4. local model against earlier rating, in N1;
  5. shared model against earlier rating, in N1.
- Capacities: 5, 10 and 20 per cent; 10 per cent is the registered primary setting.
- Intervals: the 2.5th and 97.5th percentiles over the registered 1,000 paired resamples of whole
  building groups within each authority (generator `default_rng([42, crc32(authority)])`, as in the
  frozen evaluation). In a replicate each strategy fills its places with the registered selection
  function, and the changed places are the places minus the appearances the two lists share.

## Access and checks

- The run reads the frozen forecasts, the test map and the `eligible` column of the stored cache.
  It does not read the later ratings. Nothing is decrypted and no model is opened or fitted.
- It runs on the laptop, which holds the frozen forecasts. No fitting is involved, so the cluster
  is not used.
- Before writing, the run verifies the freeze, export and cache hashes and reproduces every
  authority's stored number of test homes and of nominations for each strategy and capacity
  (`results/screening_by_authority.csv`).
- A unit test on synthetic data shows that the lists and the replicate selections equal those of
  the frozen evaluation.
- It writes to `outputs/paper4_list_turnover_20261210/` only, adds no ledger event and changes no
  file of `outputs/paper4_national_20261121/`.

## Reporting

One Supplementary table and one Supplementary Data file. The Results give the share for type
weights against the local model and for the shared model against the local model, each labelled as
computed after the later ratings had been read.

## Code

- `property_energy.national_validation.list_turnover`
- `scripts/build_paper4_list_turnover.py` (`--publish`)
- `tests/test_paper4_list_turnover.py`
