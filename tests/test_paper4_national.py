import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pyarrow.parquet as pq
import pytest

from property_energy.external_validation import pairs as two_city
from property_energy.national_validation import ledger
from property_energy.national_validation.pairs import (
    TWO_CITY_KEYS, catalogue, inventory_row, pair_inventory, read_partitions, reproduction, tenure_class,
)
from property_energy.national_validation.split import (
    META_COLUMNS, RATING_COLUMNS, UNASSIGNED, certificate_members, split_member, verify_split,
)


CANARY = "97.31"
LEEDS = "E08000035"


def _record(number, date, unit="1", **updates):
    row = dict.fromkeys(sorted(set(META_COLUMNS) | set(RATING_COLUMNS)), "example")
    row.update(certificate_number=number, address1=f"Flat {unit}", address2="1 Example Lane", address3="",
               address=f"Flat {unit}, 1 Example Lane", postcode="XX1 1XX", uprn="123", inspection_date=date,
               lodgement_datetime=date, local_authority=LEEDS, report_type="2", property_type="Flat",
               tenure="rental (private)", local_authority_label="Leeds", region="Yorkshire and The Humber",
               country="England", current_energy_efficiency="41")
    return {**row, **updates}


def _archive(path: Path, members: dict[str, list[dict]]) -> Path:
    with ZipFile(path, "w") as out:
        for name, records in members.items():
            out.writestr(name, pd.DataFrame(records).assign(current_energy_rating="G").to_csv(index=False))
        out.writestr("recommendations-2023.csv", "unrelated,table\n1,2")
    return path


def _fake_seal(store: dict):
    def seal(payload: bytes, target: Path) -> None:
        store[target.name] = payload
        target.write_bytes(b"ciphertext")
    return seal


def _cells(path: Path) -> set[str]:
    return set(pq.read_table(path).to_pandas().astype("string").stack().dropna())


def test_split_seals_later_ratings_and_partitions_by_authority(tmp_path: Path):
    records = [
        _record("a", "2023-09-30", address="Flat 1,\n1 Example Lane"),
        _record("b", "2023-10-01", current_energy_efficiency=CANARY),
        _record("c", "2023-05-01", lodgement_datetime="not a date", current_energy_efficiency=CANARY),
        _record("d", "2023-02-01", local_authority=" "),
    ]
    archive = _archive(tmp_path / "national.zip", {"certificates-2023.csv": records,
                                                   "certificates-2022.csv": [_record("e", "2022-03-01")]})
    assert certificate_members(archive) == ["certificates-2022.csv", "certificates-2023.csv"]
    root, sealed = tmp_path / "study", {}
    receipt = split_member(archive, "certificates-2023.csv", root, _fake_seal(sealed))
    assert (receipt["rows"], receipt["earlier_rows"], receipt["later_rows"]) == (4, 2, 2)
    assert (receipt["undated_rows"], receipt["unassigned_rows"]) == (1, 1)
    assert receipt["authority_rows"] == {LEEDS: 3}

    metadata = pq.read_table(root / "metadata" / "2023" / f"{LEEDS}.parquet").to_pandas()
    assert list(metadata) == list(META_COLUMNS)
    assert sorted(metadata["certificate_number"]) == ["a", "b", "c"]
    assert metadata.loc[metadata["certificate_number"].eq("a"), "address"].item() == "Flat 1,\n1 Example Lane"
    assert len(pq.read_table(root / "metadata" / "2023" / f"{UNASSIGNED}.parquet")) == 1
    earlier = pq.read_table(root / "earlier" / "2023" / f"{LEEDS}.parquet").to_pandas()
    assert list(earlier) == list(RATING_COLUMNS) and earlier["certificate_number"].tolist() == ["a"]

    readable = [path for path in root.rglob("*.parquet")]
    assert readable and all(CANARY not in _cells(path) for path in readable)
    assert (root / "sealed" / "2023.parquet.gpg").read_bytes() == b"ciphertext"
    later = pd.read_parquet(pd.io.common.BytesIO(sealed["sealed.parquet.gpg"]))
    assert sorted(later["certificate_number"]) == ["b", "c"]
    assert set(later["current_energy_efficiency"]) == {CANARY}
    assert CANARY not in json.dumps(receipt)

    assert split_member(archive, "certificates-2023.csv", root, _fake_seal({})) == receipt
    split_member(archive, "certificates-2022.csv", root, _fake_seal(sealed))
    assert not (root / "sealed" / "2022.parquet.gpg").exists()
    summary = verify_split(root, certificate_members(archive))
    assert (summary["rows"], summary["later_rows"], summary["authority_rows"]) == (5, 2, {LEEDS: 4})
    (root / "sealed" / "2023.parquet.gpg").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from its receipt"):
        verify_split(root, certificate_members(archive))


def test_split_refuses_outputs_without_a_receipt(tmp_path: Path):
    archive = _archive(tmp_path / "national.zip", {"certificates-2022.csv": [_record("e", "2022-03-01")]})
    (tmp_path / "study" / "metadata" / "2022").mkdir(parents=True)
    with pytest.raises(ValueError, match="without a receipt"):
        split_member(archive, "certificates-2022.csv", tmp_path / "study", _fake_seal({}))


def _history() -> pd.DataFrame:
    records = [_record(f"{unit}-{year}", f"{year}-05-03", unit)
               for year in (2018, 2022, 2025) for unit in ("1", "2")]
    records += [_record("unlodged-at-cut", "2023-09-29", lodgement_datetime="2024-01-01"),
                _record("late", "2026-10-02", "3")]
    records[2]["property_type"] = "Maisonette"
    records[1]["tenure"] = "Owner-occupied"
    return pd.DataFrame(records).astype("string")


def test_national_inventory_matches_the_two_authority_inventory():
    frame = _history()
    expected, expected_links = two_city.pair_inventory(frame.loc[:, list(two_city.METADATA)], LEEDS)
    report, links = pair_inventory(frame, LEEDS)
    assert report["invalid_date_rows"] == expected["invalid_date_rows"]
    assert report["after_study_end"] == expected["after_study_end"] == 1
    for period, old in expected["periods"].items():
        new = report["periods"][period]
        assert {key: new[key] for key in TWO_CITY_KEYS} == {key: old[key] for key in TWO_CITY_KEYS}
        assert new["role_and_type"] == old["role_and_type"]
        assert new["historical_missing_fields"] == old["historical_missing_fields"]
        pd.testing.assert_frame_equal(links[period][expected_links[period].columns], expected_links[period])
    assert reproduction(report, expected) == {"authority": LEEDS, "differences": {}, "largest_role_change": 0.0,
                                              "within_one_percent": True}
    test = report["periods"]["confirmation"]
    assert test["pool"]["dwellings"] + test["test"]["dwellings"] == test["pairs_before_quality_checks"] == 2
    assert "Example Lane" not in json.dumps(report)


def test_large_building_groups_leave_every_role():
    report, links = pair_inventory(_history(), LEEDS, max_group=1)
    assert report["groups_over_500"] == 1 and report["dwellings_in_groups_over_500"] >= 2
    for period in ("development", "confirmation"):
        assert report["periods"][period]["pairs_in_groups_over_500"] == 2
        assert report["periods"][period]["pool"]["dwellings"] == report["periods"][period]["test"]["dwellings"] == 0
        assert links[period].empty


def test_tenure_classes():
    values = ["owner-occupied", "Rented (private)", "rental (social)", "NO DATA!", pd.NA,
              "Not defined - use in the case of a new dwelling for which the intended tenure in not known"]
    assert [tenure_class(v) for v in values] == ["Owner-occupied", "Private rented", "Social rented",
                                                 "Unknown", "Unknown", "Unknown"]


def test_merged_codes_are_read_as_one_authority(tmp_path: Path):
    old, new = "E07000026", "E06000063"
    records = [_record("x-2018", "2018-05-03", local_authority=old, local_authority_label="Allerdale"),
               _record("x-2022", "2022-05-03", local_authority=new, local_authority_label="Cumberland"),
               _record("y-2022", "2022-06-03", "2", local_authority=new, local_authority_label="Cumberland")]
    archive = _archive(tmp_path / "national.zip", {"certificates-2022.csv": records})
    root = tmp_path / "study"
    receipt = split_member(archive, "certificates-2022.csv", root, _fake_seal({}))
    tasks = catalogue([receipt], {old: new})
    assert tasks == [{"authority": new, "codes": [new, old], "records": 3}]
    frame, audit = read_partitions(root / "metadata", tasks[0]["codes"], new)
    assert frame["local_authority"].eq(new).all() and audit["label"] == "Cumberland"
    assert audit["records_scanned"] == 3 and "local_authority_label" not in frame
    report, links = pair_inventory(frame, new)
    assert report["periods"]["development"]["pairs_before_quality_checks"] == 1
    row = inventory_row({"authority": new, "scope": audit, "pairs": report})
    assert row["size_class"] == "below 1,000" and row["local_model"] is False and row["eligible_types"] == ""
    assert row["previously_read"] is False and row["codes"] == f"{new}+{old}"


def test_reproduction_flags_changes_above_one_percent():
    base = {"authority": LEEDS, "periods": {"confirmation": {
        **dict.fromkeys(TWO_CITY_KEYS, 100),
        "role_and_type": [{"role": "test", "housing_type": "Flat", "dwellings": 100, "buildings": 9}]}}}
    moved = json.loads(json.dumps(base))
    moved["periods"]["confirmation"]["role_and_type"][0]["dwellings"] = 98
    moved["periods"]["confirmation"]["reassessed"] = 101
    result = reproduction(moved, base)
    assert result["within_one_percent"] is False and result["largest_role_change"] == pytest.approx(0.02)
    assert result["differences"]["confirmation.reassessed"] == [100, 101]
    assert result["differences"]["confirmation.test"] == [100, 98]


def test_ledger_chain(tmp_path: Path):
    path = tmp_path / "ledger.json"
    first = ledger.append(path, "intake", {"sha256": "aa"})
    second = ledger.append(path, "approval", {"words": "同意，请执行"})
    assert second["previous"] == first["sha256"] and [e["index"] for e in ledger.read(path)] == [0, 1]
    events = json.loads(path.read_text(encoding="utf-8"))
    events[0]["payload"]["sha256"] = "bb"
    path.write_text(json.dumps(events), encoding="utf-8")
    with pytest.raises(ValueError, match="chain broken"):
        ledger.read(path)
