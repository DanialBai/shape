"""Recompute the matched national comparison from the released authority counts."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def verify_files():
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        if hashlib.sha256((DATA / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {relative}")


def main():
    verify_files()
    supplement = DATA / "supplementary"
    inventory = rows(supplement / "national_authorities.csv")
    prior = {r["authority"] for r in rows(supplement / "national_authority_differences.csv")
             if r["previously_read"] == "True"}
    matched = {r["authority"] for r in inventory if r["local_model"] == "True" and r["authority"] not in prior}
    counts = [r for r in rows(supplement / "national_screening_by_authority.csv")
              if r["authority"] in matched and r["capacity_percent"] == "10" and r["sap_below"] == "55"]
    accuracy = {r["model"]: r for r in rows(supplement / "national_accuracy.csv") if r["set"] == "N1"}
    reference = {r["model"]: r for r in rows(DATA / "figures/figure3a.csv")}
    print(f"{len(matched)} matched authorities, 10% review capacity, later SAP below 55")
    print(f"{'Strategy':22s}  {'MAE (SAP points)':>16s}  {'Coverage':>9s}")
    for model, ref in reference.items():
        group = [r for r in counts if r["model"] == model]
        if {r["authority"] for r in group} != matched or len(group) != len(matched):
            raise ValueError(f"Incomplete or duplicated authority coverage for {model}")
        n, listed, low, covered = (sum(int(r[field]) for r in group)
                                   for field in ("dwellings", "nominated", "low_total", "found"))
        if (n, listed, low, covered) != tuple(int(ref[field]) for field in
                ("test_homes", "nominations", "later_E_to_G", "listed_later_E_to_G")):
            raise ValueError(f"Counts differ from Figure 3 for {model}")
        percent, mae = 100 * covered / low, float(accuracy[model]["mae"])
        if abs(percent - float(ref["coverage_percent"])) > 1e-9 or abs(mae - float(ref["mae"])) > 1e-9:
            raise ValueError(f"Estimates differ from Figure 3 for {model}")
        print(f"{ref['strategy']:22s}  {mae:16.2f}  {percent:8.1f}%")
    urban = next(r for r in rows(supplement / "national_urban_rural.csv")
                 if r["grouping"] == "flag" and r["level"] == "Urban")
    print("\nUrban authorities, subsequent analysis")
    for strategy in ("earlier", "local", "shared"):
        print(f"{strategy:10s} {100 * int(urban['found_' + strategy]) / int(urban['low_total']):.1f}%")
    turnover = next(r for r in rows(supplement / "national_list_turnover.csv")
                    if (r["first"], r["second"], r["set"], r["capacity_percent"]) == ("shared", "local", "N1", "10"))
    print(f"\nShared vs local review places reassigned: {100 * int(turnover['changed_places']) / int(turnover['places']):.1f}%")


if __name__ == "__main__":
    main()

