from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from property_energy.external_validation.pairs import METADATA, pair_counts, read_metadata
from property_energy.external_validation.prepare import ID, QUALITY_FIELDS, select_quality


def _record(number, date, unit="1", **updates):
    row = dict.fromkeys(METADATA, "example")
    row.update(certificate_number=number, address1=f"Flat {unit}", address2="1 Example Lane",
               address3="", address=f"Flat {unit}, 1 Example Lane", postcode="XX1 1XX",
               uprn="123", inspection_date=date, lodgement_datetime=date,
               local_authority="E08000035", report_type="2", property_type="Flat")
    return {**row, **updates}


def test_preflight_preserves_buildings_snapshots_and_mask(tmp_path: Path):
    records = [_record(f"{unit}-{year}", f"{year}-05-03", unit)
               for year in (2018, 2022, 2025) for unit in ("1", "2")]
    records += [_record("unlodged-at-cut", "2023-09-29", lodgement_datetime="2024-01-01"),
                _record("foreign", "2024-05-01", local_authority="E06000043")]
    records[2]["property_type"] = "Maisonette"
    frame = pd.DataFrame(records).assign(current_energy_efficiency="unreadable canary",
                                        current_energy_rating="unreadable canary")
    archive = tmp_path / "city.zip"
    with ZipFile(archive, "w") as out:
        out.writestr("city/certificates.csv", frame.to_csv(index=False))
        out.writestr("city/recommendations.csv", "unrelated,table\n1,2")
    metadata, audit = read_metadata([archive], "E08000035")
    assert set(metadata) == set(METADATA)
    assert audit["outside_authority"] == 1
    result = pair_counts(metadata, "E08000035")
    dev, test = result["periods"].values()
    assert dev["pairs_before_quality_checks"] == test["pairs_before_quality_checks"] == 2
    assert dev["paired_buildings"] == test["paired_buildings"] == 1
    assert len({r["role"] for r in dev["role_and_type"] + test["role_and_type"]}) == 1
    assert {r["housing_type"] for r in test["role_and_type"]} == {"Flat", "Maisonette"}
    assert "Example Lane" not in str(result)


def test_latest_followup_and_identity_evidence(tmp_path: Path):
    records = [_record("base", "2019-01-01"), _record("existing", "2024-01-01"),
               _record("last-new", "2026-01-01", report_type="3"),
               _record("after-cut", "2026-10-02")]
    src = tmp_path / "certificates.csv"
    pd.DataFrame(records).to_csv(src, index=False)
    frame, _ = read_metadata([src, src], "E08000035")
    r = pair_counts(frame, "E08000035")
    assert r["after_study_end"] == 1
    assert r["periods"]["confirmation"]["latest_followup_rdsap"] == 0
    frame.loc[frame["certificate_number"] == "last-new", ["report_type", "postcode"]] = ["2", "XX2 2XX"]
    r = pair_counts(frame, "E08000035")
    assert r["periods"]["confirmation"]["pairs_before_quality_checks"] == 0
    with pytest.raises(ValueError, match="authority"):
        pair_counts(frame, "E06000043")


def test_selective_projection_checks_dates_before_ratings_and_handles_quoted_newline(tmp_path):
    source = tmp_path / "certificates.csv"
    data = [{ID: str(n), "lodgement_datetime": date, "address": "street\nunit",
             **dict.fromkeys(QUALITY_FIELDS, str(n))}
            for n, date in ((1, "2018-02-03"), (2, "2022-02-03"), (3, "2025-02-03"))]
    pd.DataFrame(data).to_csv(source, index=False)
    held = select_quality(source, {"2"}, start="2020-10-01", end="2023-10-01")
    assert held[ID].tolist() == ["2"]
    assert "address" not in held
    with pytest.raises(ValueError, match="permitted upper"):
        select_quality(source, {"3"}, start=None, end="2023-10-01")
