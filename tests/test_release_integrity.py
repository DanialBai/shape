"""Integrity checks for the public SHAPE data, study records and frozen code."""
import csv
import hashlib
import json
import math
import re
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
    actual = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert set(paths) == actual
    assert len(list((DATA / "supplementary").glob("*.csv"))) == 23
    assert "six_city/below_c_membership.csv" not in paths
    assert "six_city/final_fit_cost.csv" in paths


def test_table_index_matches_release():
    index = (ROOT / "docs/tables.md").read_text(encoding="utf-8")
    entries = re.findall(r"^\| (S?\d+) \| [^|]+\| \[.+?\]\(\.\./data/manuscript_tables/([^)]+)\)", index, re.M)
    assert [n for n, _ in entries] == ["1", *(f"S{i}" for i in range(1, 56))]
    sources = dict(entries)
    assert sources["1"] == "tables/national_tests_v5.tex"
    assert sources["S11"] == "si_tables/reassessment_screening_v3.tex"
    assert sources["S36"] == "tables/arms.tex"
    assert sources["S55"] == "si_tables/x3.tex"
    folder = DATA / "manuscript_tables"
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*.tex")}
    assert len(files) == len(entries) and set(sources.values()) == files
    labels = set()
    for n, path in entries:
        if path.startswith("tables/"):
            continue  # Table 1 and S36 have their captions and labels in the parent document.
        text = (folder / path).read_text(encoding="utf-8")
        label, = re.findall(r"\\label\{(tab:[^}]+)\}", text)
        assert label not in labels
        labels.add(label)
        assert path.startswith("si_tables/obs_") == (14 <= int(n[1:]) <= 32)
    for path in files:
        text = (folder / path).read_text(encoding="utf-8")
        assert set(re.findall(r"\\ref\{(tab:[^}]+)\}", text)) <= labels


def test_supplementary_figure_numbers_and_targets():
    """S5/S6 use pooling curves and S7/S8 use segment differences, each in SAP then EI order."""
    terms = records(DATA / "supplementary/pooled_terms.csv")
    cells = records(DATA / "supplementary/segment_cells.csv")
    for target, curve, segments in [("SAP", 5, 7), ("EI", 6, 8)]:
        reference = {(r["family"], r["scheme"], r["term"]): r for r in terms
                     if r["target"] == target and r["pool"] == "five_city"}
        points = [r for r in records(DATA / f"figures/figure_s{curve}.csv") if r["panel"] in ("a", "b")]
        assert points
        for row in points:
            term = "P_w* - G" if row["w"] == "w*" else f"P_{float(row['w']):g} - G"
            source = reference[row["family"], row["scheme"], term]
            for key in ("estimate", "low", "high"):
                assert math.isclose(float(row[key]), float(source[key]), abs_tol=1e-12)
        expected = {(r["city"], r["family"], r["scheme"], r["segment"]): r["net"]
                    for r in cells if r["target"] == target and r["scheme"] in ("T", "A")}
        plotted = [r for r in records(DATA / f"figures/figure_s{segments}.csv") if r["panel"] == "a" and r["net"]]
        assert plotted
        for row in plotted:
            net = expected[row["city"], row["family"], row["scheme"], row["segment"]]
            assert math.isclose(float(row["net"]), float(net), abs_tol=1e-12)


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
