# National reassessment screening: execution record

Date: 2026-11-21
Status: Steps 0–3 of [the registration](2026-11-21-paper4-national-census-registration.md) §7 are complete and this record is step 4. The author gave the go decision on 2026-11-21 after the preflight report, with this record unchanged. The decision authorises steps 5–9: preparation with earlier ratings, the fits, the freeze, the one-time unsealing on the laptop and the report. No rating had been read when the decision was given.

## What ran

- **Source.** `data/domestic-csv.zip`, 8,317,784,039 bytes, SHA-256 `66e0f37f665b070d1ebc9326f0e2304e75829a0bfdbd7ca5b2d9337b2c058494`, copied to the CREATE namespace and verified there.
- **Sealing.** Encryption on CREATE and decryption on the study laptop were verified.
- **Split.** Slurm array 38793694, code release `7e47e14db5f6e90d`: 19 yearly certificate files, 30,529,452 rows. 25,279,127 rows were lodged before 1 October 2023; 5,250,325 rows were lodged from that date and exist only as ciphertext in `sealed/2023–2026.parquet.gpg`. Every lodgement date parsed. All 11,169 output files match their receipts.
- **Archive.** The cluster copy is now `intake/domestic-csv.zip.gpg` (SHA-256 `6db3a8163bb0fd7bdc28a3ab19a6a4a93fdc241d0e339d7dc673a87920931087`); the plaintext copy on the cluster was removed. The laptop keeps the original.
- **Pair inventories.** Slurm array 38793846: 318 authorities, all completed. Row-level links stay in `linkage/` on the cluster.
- **Code.** Package `property_energy.national_validation`, CLI `scripts/paper4_national.py`, laptop summary `scripts/report_paper4_national_preflight.py`, tests `tests/test_paper4_national.py`; the full suite passes.

## Authorities

The archive carries the same 318 current codes in every yearly file (296 in England, 22 in Wales), so no code is merged. 29,475 rows have no authority code and are excluded; 21,292 of them were lodged in 2026.

Counts are pairs before the quality checks. The final classes of registration §4 are fixed in the preparation step from the cleaned development pools, by the registered thresholds.

| Set | Authorities | Development pool | Test dwellings |
|---|---:|---:|---:|
| All | 318 | 1,459,380 | 373,820 |
| Primary | 310 | 1,341,998 | 342,909 |
| Previously read | 8 | 117,382 | 30,911 |
| N1, local model | 307 | 1,340,417 | 342,591 |
| N2, at least one eligible type | 158 | 977,300 | 248,051 |
| N3, pool of 1,000–3,999 | 180 | 465,608 | 121,717 |

Rutland (993), City of London (565) and Isles of Scilly (23) fall below the local-model minimum. Three building groups exceed 500 dwellings (Manchester, Islington, Tower Hamlets); they remove one pair.

## Reproduction of the two-authority inventories

Brighton and Hove is identical to the inventory of 19 November. Leeds differs in the test window by 14 pairs of 32,833 and by 3 test-role dwellings of 4,835 (0.06%), inside the 1% rule. The national archive holds 845 Leeds certificates that the download of 19 November lacks, all lodged from 13 October 2025, 818 of them new-dwelling assessments. No certificate is in the download only, and the 439,014 shared certificates agree in dates and assessment type. The national pairing code applied to the local Leeds download returns the inventory of 19 November exactly.

## Reporting strata fixed before any rating is read

- **Tenure** of the earlier certificate: owner-occupied if the text contains "owner", private rented if it contains "private", social rented if it contains "social", otherwise unknown. In the primary test set 112,036 are owner-occupied, 52,472 private rented, 59,119 social rented and 119,282 unknown.
- **Region and country**: the archive's `region` and `country` columns.
- **Assessment period**: follow-up lodged before or from 15 June 2025.

## Plan after the go decision

1. Preparation on CREATE, one task per authority: quality checks of the earlier certificates and of the development follow-ups with the earlier ratings, model tables of the 17 descriptors without identifiers, partitions, the carried-forward SAP, and the final classes. The pair inventory is recomputed and must equal this record.
2. Local fits: families, grid, folds and weights as in the 19 November execution record, for 315 authorities. Estimated 1,160 core-hours.
3. Shared fits: one model per family on about 1.2 million fitting rows.
4. Assembly, freeze, and the one-time unsealing and evaluation on the laptop.

The laptop receives forecasts, maps, hashes and results by explicit filename. Addresses, postcodes and UPRNs stay in the namespace.

## Timing diagnostic of 22 November 2026

The shared XGBoost and Random Forest fits (Slurm jobs 38795254 and 38795256, started 21 November 13:38 UTC, limit 48 hours) were still running after 19 hours. They write no progress and save nothing before they end, so four short jobs (38807268 to 38807271) timed the same fits on the same development rows with the registered settings: 60 boosting rounds of each XGBoost candidate and the first 16 trees of each Random Forest candidate.

- **Scope:** the jobs read the development frames of the shared fits, whose earlier ratings were read at preparation. They wrote timings only: no forecast, no cache entry and no registered output. No later rating was read.
- **Matrix:** 1,197,747 fitting rows, 3,030 one-hot columns, 19,162,431 non-zero entries.
- **XGBoost:** 11.3 and 11.5 seconds per round at depth 4, 16.5 and 16.8 at depth 6. Four candidates of 2,000 rounds take about 31 hours.
- **Random Forest:** the first 16 trees took 1,864, 1,111 and 701 seconds at leaf sizes 1, 2 and 5. Three candidates of 300 trees take about 19 hours at this rate.
- **Cost:** 37 core-hours.

The script, job file and outputs are in `outputs/paper4_national_20261121/diagnostics/timing_20261122/`, and the ledger records the diagnostic as event `timing_diagnostic`. The estimate of step 3 made before the go decision (five to nine hours per family) was too low.

## Fits and export, 21–22 November 2026

This section was written before the freeze. No rating lodged from 1 October 2023 had been read.

**Preparation.** Slurm array 38794780, code release `c7750f077111a6ea`, 318 authorities. It read the earlier certificates of 1,833,200 pairs and the follow-up ratings of the 1,459,380 development pairs. The quality checks excluded 3,372 earlier certificates and 932 development follow-ups. The classes of registration §4 are fixed from the cleaned pools.

| Set | Authorities | Development pool | Test dwellings | Test buildings |
|---|---:|---:|---:|---:|
| All | 318 | 1,455,666 | 373,315 | 342,389 |
| Primary | 310 | 1,338,591 | 342,443 | 316,529 |
| Previously read | 8 | 117,075 | 30,872 | 25,860 |
| N1, local model | 307 | 1,337,012 | 342,126 | 316,245 |
| N2, at least one eligible type | 158 | 974,745 | 247,696 | 226,284 |
| N3, pool of 1,000–3,999 | 181 | 468,485 | 122,472 | 117,486 |
| Shared model only | 3 | 1,579 | 317 | 284 |

N3 has 181 authorities against 180 in the count before the quality checks.

**Local fits.** Slurm array 38795257 fitted 315 authorities in 3,252 jobs: 813 per family, 1,260 final fits and 1,992 fold fits, on zen2 and zen3 nodes with 16 cores. Housing-type weights were chosen in 221 authority-type cells per family (155 House, 66 Flat). CatBoost chose the weights 0, 0.1, 0.25, 0.5 and 1 in 50, 65, 45, 42 and 19 cells.

**Shared fits.** Each family was fitted once on 1,197,747 rows, tuned on 257,919 rows and gave 373,315 forecasts, on zen2 nodes with 16 cores.

| Family | Slurm job | Selected setting | Validation MAE | Fit time |
|---|---|---|---:|---:|
| CatBoost | 38795253 | depth 8, L2 3.0, round 2,000 | 4.999 | 1 h 03 min |
| XGBoost | 38795254 | depth 6, minimum child weight 5, round 2,000 | 5.031 | 28 h 17 min |
| Random Forest | 38795256 | leaf size 5, 300 trees | 5.061 | 20 h 41 min |
| Ridge | 38795255 | alpha 10 | 5.236 | 2 min |

Both boosted models selected the last of the 2,000 registered rounds, so their validation error was still falling at the registered limit.

**Export.** Slurm job 38818179 joined the local and shared forecasts of every test dwelling. The laptop copies in `outputs/paper4_national_20261121/exports/` equal the cluster files.

| File | SHA-256 |
|---|---|
| `forecasts.parquet` | `56648cac83b639330390f409398257d9346b9fedc4dd99a792969c0085af1f06` |
| `test_map.parquet` | `2b84442be69627686608bb34d4e1c869b5043d4a21a0951094b30e90b5fd4373` |
| `authorities.csv` | `2866b4cf58f6e24bdcbbc60f36b383349c486a2e8345756082ccabcb059420a7` |
| `model_selection.json` | `1a0920b49a0ca3ab77c176f2b281fd18bfee58e627e4cfd1af947f96b022c6cf` |

The test map holds the follow-up certificate number, a hashed building group, the housing type, the tenure class, the earlier SAP and the assessment period of each test dwelling. It holds no address, postcode or UPRN.

**Sealed files.** `outputs/paper4_national_20261121/sealed_manifest.json` lists the SHA-256 of the four ciphertext files from the split receipts. The cluster files, hashed again on 22 November, equal them. The ciphertext is copied to the laptop after the freeze.

**Cost.** The jobs after the go decision used 1,850 core-hours: preparation 35, local fits 971, shared fits 805, the timing diagnostic 37 and the export 0.5. The split and the pair inventories before it used 37.
