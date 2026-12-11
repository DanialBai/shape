# Paper 4 national screening by rural urban class

Status: approved by the author on 2026-12-07. Every definition below was
fixed before any quantity was computed. The analysis lies beyond registration §6 of
`2026-11-21-paper4-national-census-registration.md` and is reported as **computed after the
unsealing**, descriptively and without a criterion.

## Purpose

Paper 4 is written for an urban readership, and its national test covers every local authority of
England and Wales. The paper therefore states how many of the test homes lie in urban authorities
and whether the three screening strategies order in the same way there.

## Classification

- Source: Office for National Statistics, Rural Urban Classification (2021) of Local Authority
  Districts (2024) in England and Wales, Open Geography Portal table `LAD24_RUC21_EW_LU`
  (318 rows; Open Government Licence v3.0).
- Join: by authority code. The study uses the 2025 codes of Barnsley (`E08000038`) and Sheffield
  (`E08000039`); they take the class of the 2024 districts of the same name (`E08000016`,
  `E08000019`).
- Primary grouping: the table's `Urban_rural_flag` (Urban, Rural).
- Secondary grouping: the four district categories given by the text of `RUC21NM` before the
  colon (Urban, Intermediate urban, Intermediate rural, Majority rural).
- The classification is joined to authority-level results only. It is never joined to dwellings and
  is no model input, filter or weight.

## Population and quantities

- Authorities: the registered N1 set, the 307 authorities of the primary set with a local model.
- Setting: CatBoost, review capacity 10%, later SAP rating below 55 (the registered primary
  setting).
- For each class: authorities, test homes, nominations, homes later rated below 55, homes found by
  the earlier rating, the local model and the shared model, and recall.
- Differences in homes found: local model minus earlier rating, shared model minus local model,
  shared model minus earlier rating, with the difference per 100 nominations.
- Intervals: the 2.5th and 97.5th percentiles of the registered 1,000 paired resamples of whole
  building groups within each authority (`evaluate_authority` of the frozen evaluation module,
  imported unchanged, same generator), summed over the authorities of a class.

## Access and checks

- The run reads the frozen forecasts and the stored cache of later ratings on the laptop, as the
  report script of 2026-11-22 did. The cluster holds the later ratings only as ciphertext, so the
  run stays on the laptop. Nothing is decrypted and no model is opened or fitted.
- Before writing, the run verifies the freeze, export and cache hashes, reproduces the stored
  contrasts of the N1 set exactly (homes found and interval ends of local against earlier rating,
  shared against local and shared against earlier rating) and reproduces every authority's stored
  counts.
- It writes to `outputs/paper4_national_urban_rural_20261207/` only, adds no ledger event and
  changes no file of `outputs/paper4_national_20261121/`.

## Code

- `scripts/fetch_paper4_rural_urban.py` (one-off fetch with provenance)
- `property_energy.national_validation.urban_rural`
- `scripts/build_paper4_national_urban_rural.py`
- `tests/test_paper4_national_urban_rural.py`
