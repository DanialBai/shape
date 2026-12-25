"""Integrity checks for the public SHAPE data, study records and frozen code."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHARING = DATA / "national" / "sharing"


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_freeze_and_release_provenance():
    provenance = json.loads((ROOT / "docs/provenance.json").read_bytes())
    summary = json.loads((SHARING / "summary.json").read_bytes())
    assert summary["freeze_sha256"] == provenance["study_freeze_sha256"]["supplement"]
    for path, expected in provenance["frozen_code_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    for name, expected in provenance["public_supplement_document_sha256"].items():
        path = ROOT / "docs/superpowers/specs" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name


def test_manifest_covers_distributed_inputs():
    entries = (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    paths = [line.split("  ", 1)[1] for line in entries]
    assert len(set(paths)) == len(paths)
    assert not any(Path(p).name == "b_donor_pairs.csv" for p in paths)
    for folder in ("supplementary", "manuscript_tables", "figures", "national/sharing"):
        included = {p for p in paths if p.startswith(folder + "/")}
        actual = {p.relative_to(DATA).as_posix() for p in (DATA / folder).rglob("*")
                  if p.is_file() and p.suffix in {".tex", ".csv", ".json"}}
        assert actual == included
    assert len(list((DATA / "supplementary").glob("*.csv"))) == 23
    assert len(list((DATA / "manuscript_tables").rglob("*.tex"))) == 61


def test_authority_folds_and_donor_summaries():
    design = SHARING / "design"
    population = records(design / "authorities.csv")
    codes = {r["authority"] for r in population}
    assert len(codes) == len(population) == 318
    folds = records(design / "folds.csv")
    assert len(folds) == len(codes)
    assert {r["authority"]: r["fold"] for r in folds} == {r["authority"]: r["fold"] for r in population}
    assert sorted(sum(int(r["fold"]) == i for r in folds) for i in range(10)) == [31] * 2 + [32] * 8
    donors = {r["authority"] for r in population if r["local_model"] == "True"}
    assert len(donors) == 315
    targets = records(DATA / "supplementary/sharing_authority_donors.csv")
    assert len(targets) == 2 * len(codes)
    assert {(r["authority"], r["family"]) for r in targets} == {
        (c, family) for c in codes for family in ("catboost", "ridge")
    }
    for row in targets:
        available = donors - {row["authority"]}
        assert int(row["donors"]) == len(available)
        for key in ("donor_nearest", "donor_largest", "donor_region", "best_donor"):
            assert row[key] in available
    for panel in ("a", "b"):
        deciles = records(DATA / "figures" / ("figure4" + panel + ".csv"))
        assert len(deciles) == 10
        assert sum(int(r["pairs"]) for r in deciles) == 96398
    assert sum(int(r["authorities"]) for r in records(DATA / "figures/figure4c.csv")) == 307
