# SHAPE

**Sharing Housing Assessments to Predict Efficiency**

Data and code for *Cities model housing energy performance better together than alone or by housing type*. The study asks how a housing team should predict the next assessment and allocate a fixed number of reviews. It compares models fitted by housing type, across the local stock and across local authorities in England and Wales.

## Reproduce the main result

From the repository root, run the following command with Python. It uses the standard library and the supplied aggregate data.

```shell
python scripts/reproduce_results.py
```

The script checks the data checksums and sums the published authority counts on the same 307-authority set. With review places for 10% of homes, local models have a mean absolute error of 5.12 SAP points and cover 48.3% of the homes later assessed as E–G. The shared model gives 4.84 points and 52.6%. The script also prints the housing-type strategies, the earlier-assessment baseline, urban-authority coverage and list turnover.

## Reproduce the figures and run the tests

The study used Python 3.9.21. In an environment with Python 3.9, install the recorded dependencies and the local package.

```shell
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python scripts/reproduce_figures.py --output results/figures
python -m pytest
```

The figure command renders Figures 2–7 and S1–S5 as PDF, SVG and PNG from the distributed tables. Figure 1 is the study-design diagram. The tests exercise the study code with synthetic fixtures.

## Find the data and methods

| Material | Location |
|---|---|
| Nineteen Supplementary Data files, figure source tables, geographic data and the published table fragments | [Data guide](docs/data.md) |
| National preparation, fitting, evaluation and subsequent analyses | [National study code](src/property_energy/national_validation) |
| Two-authority pilot in Leeds and Brighton and Hove | [Pilot study code](src/property_energy/external_validation) |
| Six-city training, decomposition, rule and evaluation | [Six-city study code](src/property_energy/modeling) |
| Dated protocols, compute environment, raw-input requirements and CREATE worker versions | [Study replication notes](docs/replication.md) |

## Original records and attribution

The national study used the domestic archive dated 1 November 2026. The government service supplies address-level records for England and Wales through GOV.UK One Login and sets the conditions of use. Authority-level downloads were also used for the pilot and six-city work. [Get energy performance of buildings data](https://get-energy-performance-data.communities.gov.uk/) · [Data protection requirements](https://get-energy-performance-data.communities.gov.uk/guidance/data-protection-requirements) · [Licensing restrictions](https://get-energy-performance-data.communities.gov.uk/guidance/licensing-restrictions)

The Office for National Statistics supplied the December 2025 local authority district boundaries and the 2021 Rural Urban Classification of 2024 districts. The map contains OS data © Crown copyright and database right 2025. Both ONS products are licensed under the Open Government Licence v3.0. [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)

