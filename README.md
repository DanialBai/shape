# SHAPE

**Sharing Housing Assessments to Predict Efficiency**

Data and code for *Data pooling versus specialisation in AI models for housing energy assessment*.

Should a housing team train one local model, fit separate models by housing type or use a shared national model? We compare these choices across England and Wales. We also test how well a model trained by one authority works in another. The national study follows homes with an earlier assessment and a recorded reassessment in a later three-year window.

## Reproduce the main results

Run this command from the repository root. It uses the Python standard library and the public aggregate data.

```shell
python scripts/reproduce_results.py
```

Each authority places 10% of its reassessed test homes on a simulated review list. Coverage is the share of homes later rated E–G (SAP below 55) that appear on that list. The comparison below uses CatBoost in the same 307 authorities, with 341,741 test homes. Error is measured in SAP points.

| How the list was made | Mean absolute error | Coverage |
|---|---:|---:|
| Earlier rating carried forward | 8.65 | 45.0% |
| Local model trained on the authority’s own records | 5.12 | 48.3% |
| Separate local models by housing type | 5.13 | 47.9% |
| Local models with weights selected by housing type | 5.12 | 48.1% |
| Borrowed model from the authority with the most similar housing stock | 5.28 | 46.7% |
| Pooled model trained without the target authority’s records | 4.85 | 52.6% |
| Shared model trained across all authorities | 4.84 | 52.6% |

With 34,043 review places, the shared model identified 8,899 of the 16,920 homes later rated E–G. Local models identified 8,170. The difference was 729 homes (paired 95% interval 622 to 824). Matching the shared model’s coverage required 39,831 places with local models. See [Tables S17 and S21](docs/tables.md).

The registered national tests N1–N3 use different sets of authorities. N3 compares shared and local models in 181 authorities with 1,000–3,999 development homes. Coverage was 51.6% and 47.2%, respectively. The borrowed, pooled-without-own, regional and pool-size comparisons were added after the later ratings had been read. Their criteria S1–S3 were set before the additional models were fitted.

The script verifies the data checksums, sums authority counts where available, checks the six comparisons against the published tables and reads the paired intervals. It also checks the random pool sizes, review capacity for equal coverage, urban results and list turnover. Recomputing the paired intervals from individual predictions requires the original study records.

## Reproduce figures and run tests

The study used Python 3.9.21. In a Python 3.9 environment, install the recorded dependencies and the local package.

```shell
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/reproduce_figures.py --output results/figures
python -m pytest
```

The figure command renders Figures 2–8 and S1–S9 as PDF, SVG and PNG. Figure 1 is the study-design diagram. Tests use synthetic fixtures and the distributed aggregate files.

## Find the data and methods

| Material | Location |
|---|---|
| Aggregate study data, plotted values and geographic inputs | [Data guide](docs/data.md) |
| Table 1 and Supplementary Tables S1–S55 | [Table index and LaTeX sources](docs/tables.md) |
| National tests and the subsequent comparisons | [Analysis code](src/property_energy/national_validation) · [Additional aggregate tables](data/national/sharing) |
| Two-authority pilot in Leeds and Brighton and Hove | [Pilot code](src/property_energy/external_validation) |
| Six-city training, decomposition, rule and evaluation | [Six-city code](src/property_energy/modeling) |
| Study protocols, analysis environments and input requirements | [Replication notes](docs/replication.md) · [Checksums](docs/provenance.json) |
| Own, borrowed and shared models | [Protocol of 23 December 2026](docs/superpowers/specs/2026-12-23-paper4-national-own-borrowed-shared-registration.md) · [Execution record](docs/superpowers/specs/2026-12-23-paper4-national-supplement-execution.md) |

## Original records and attribution

The national study used the domestic archive dated 1 November 2026. The government service supplies address-level records for England and Wales through GOV.UK One Login and sets the conditions of use. Authority-level downloads were also used for the pilot and six-city work. [Get energy performance of buildings data](https://get-energy-performance-data.communities.gov.uk/) · [Data protection requirements](https://get-energy-performance-data.communities.gov.uk/guidance/data-protection-requirements) · [Licensing restrictions](https://get-energy-performance-data.communities.gov.uk/guidance/licensing-restrictions)

The Office for National Statistics supplied the December 2025 local authority district boundaries and the 2021 Rural Urban Classification of 2024 districts. The map contains OS data © Crown copyright and database right 2025. Both ONS products are licensed under the Open Government Licence v3.0. [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)

