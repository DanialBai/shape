"""Reproduce the national comparisons using only published aggregate data."""
import csv
import hashlib
import math
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHARING = DATA / "national" / "sharing"


class Estimate(NamedTuple):
    mae: float
    listed_low: int


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def verify_files():
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        if hashlib.sha256((DATA / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch in {relative}")


def primary(row):
    return (row["capacity_percent"], row["sap_below"]) == ("10", "55")


def matched_rows(records, authorities, label):
    group = [r for r in records if r["authority"] in authorities]
    if len(group) != len(authorities) or {r["authority"] for r in group} != authorities:
        raise ValueError(f"Incomplete or duplicated authority coverage for {label}")
    return group


def total(group, field):
    return sum(int(r[field]) for r in group)


def weighted_mae(group, field):
    return math.fsum(float(r[field]) * int(r["test_homes"]) for r in group) / total(group, "test_homes")


def check(value, reference, label):
    # The subsequent analyses were released to ten significant digits.
    if not math.isclose(value, float(reference), rel_tol=0, abs_tol=5e-8):
        raise ValueError(f"{label}: computed {value}, expected {reference}")


def national_results(supplement, matched, counts):
    accuracy = {r["model"]: float(r["mae"]) for r in rows(supplement / "national_accuracy.csv")
                if r["set"] == "N1"}
    estimates = {}
    for ref in rows(DATA / "figures/figure_s1a.csv"):
        model = ref["model"]
        group = matched_rows((r for r in counts if r["model"] == model), matched, model)
        n, listed, low, covered = (total(group, k) for k in ("dwellings", "nominated", "low_total", "found"))
        if (n, listed, low, covered) != tuple(int(ref[k]) for k in
                ("test_homes", "nominations", "later_E_to_G", "listed_later_E_to_G")):
            raise ValueError(f"Counts differ from Figure S1 for {model}")
        check(100 * covered / low, ref["coverage_percent"], model)
        check(accuracy[model], ref["mae"], model)
        estimates[model] = Estimate(accuracy[model], covered)
    return estimates


def check_contrast(row, first, second, low, places, figure):
    """Check Table 1 counts and Figure 3b using the published paired intervals."""
    name = row["contrast"]
    difference = first - second
    if (difference, low) != (int(row["found_difference"]), int(row["low_total"])):
        raise ValueError(f"Inconsistent contrast for {name}")
    check(int(row["authorities"]), figure["authorities"], name)
    for value, column in [(difference, "per_100_listed"), (float(row["found_lo"]), "low"),
                          (float(row["found_hi"]), "high")]:
        check(100 * value / places, figure[column], name)
    lo, hi = float(row["found_lo"]), float(row["found_hi"])
    if name in ("N2", "S2"):
        met = -places / 100 <= lo <= hi <= places / 100
    else:
        met = hi < 0 if name == "S3" else lo > 0
    label = figure["row"].replace("\u2212", "vs").replace("\u2013", "-")
    print(f"{name}  {label} ({row['authorities']} authorities)\n"
          f"    {100 * first / low:.1f}% vs {100 * second / low:.1f}%"
          f"  difference {difference:+d} [{lo:+.0f}, {hi:+.0f}]  criterion {'met' if met else 'not met'}")


def registered_tests(supplement, inventory, matched, counts, intervals):
    sets = {"N1": matched,
            "N2": matched & {r["authority"] for r in inventory if r["modelled_types"]},
            "N3": matched & {r["authority"] for r in inventory if 1000 <= int(r["pool_dwellings"]) < 4000}}
    tests = {r["contrast"]: r for r in rows(supplement / "national_contrasts.csv")
             if primary(r) and r["family"] == "catboost" and r["set"] == r["contrast"]}
    print("\nRegistered tests")
    for name, ids in sets.items():
        row = tests[name]
        covered = []
        for arm, reference in [("arm", "found_a"), ("reference", "found_b")]:
            model = row[arm] if row[arm] == "carry_sap" else "catboost_" + row[arm]
            group = matched_rows((r for r in counts if r["model"] == model), ids, model)
            for field, key in [("nominated", "nominations"), ("low_total", "low_total"), ("found", reference)]:
                check(total(group, field), row[key], name)
            covered.append(total(group, "found"))
        check(len(ids), row["authorities"], name)
        check_contrast(row, *covered, int(row["low_total"]), int(row["nominations"]), intervals[name])


def sharing_results(supplement, matched, estimates, low, places, intervals):
    donors = matched_rows((r for r in rows(supplement / "sharing_authority_donors.csv")
                           if r["family"] == "catboost"), matched, "donors")
    for rule in ("donor_nearest", "donor_largest", "donor_region"):
        estimates["catboost_" + rule] = Estimate(
            weighted_mae(donors, "mae_" + rule), total(donors, "listed_low_" + rule))
    contrasts = {r["contrast"]: r for r in rows(supplement / "sharing_contrasts.csv")
                 if primary(r) and r["family"] == "catboost" and r["set"] == "307 authorities"}
    for name in ("S1", "regional against shared"):
        row = contrasts[name]
        estimates[row["first"]] = Estimate(float(row["mae_first"]), int(row["found_first"]))
    print("\nSubsequent analyses (criteria fixed before fitting the additional models)")
    for name in ("S1", "S2", "S3"):
        row = contrasts[name]
        check(len(matched), row["authorities"], name)
        check(places, row["places"], name)
        first, second = (estimates[row[key]] for key in ("first", "second"))
        for estimate, key in [(first, "first"), (second, "second")]:
            check(estimate.listed_low, row["found_" + key], name)
            check(estimate.mae, row["mae_" + key], name)
        check_contrast(row, first.listed_low, second.listed_low, low, places, intervals[name])
    # The full shared model and the model excluding the target fold have different paired intervals.
    full = contrasts["shared against own, registered arms"]
    shared, local = estimates["catboost_shared"], estimates["catboost_global"]
    gain = shared.listed_low - local.listed_low
    for value, key in [(len(matched), "authorities"), (places, "places"), (low, "low_total"),
                       (shared.listed_low, "found_first"), (local.listed_low, "found_second"),
                       (gain, "found_difference"), (100 * gain / low, "coverage_difference")]:
        check(value, full[key], key)
    print(f"\nShared vs local models at {places:,} review places (Table S21)")
    print(f"Listed E-G homes: {shared.listed_low:,} vs {local.listed_low:,} of {low:,}"
          f"  difference {gain:+d} [{float(full['found_lo']):+.0f}, {float(full['found_hi']):+.0f}]")
    pairs = total(donors, "donors")
    gain = 100 * total(donors, "donors_with_lower_mae_than_local") / pairs
    relation = next(r for r in rows(SHARING / "b_transfer_relation.csv") if r["family"] == "catboost")
    check(pairs, relation["pairs"], "Donor-target pairs")
    check(gain, relation["share_of_pairs_with_a_gain_percent"], "Lower donor MAE")
    print(f"\nAcross {pairs:,} donor-target pairs, the donor had lower MAE in {gain:.1f}% of pairs.")


def authority_comparison(differences):
    summary = next(r for r in rows(SHARING / "a1_summary.csv")
                   if r["family"] == "catboost" and r["set"] == "307 authorities")
    lower = sum(float(r["catboost_mae_shared"]) < float(r["catboost_mae_local"]) for r in differences)
    change = [int(r["catboost_listed_low_shared"]) - int(r["catboost_listed_low_local"]) for r in differences]
    more, equal, fewer = sum(v > 0 for v in change), change.count(0), sum(v < 0 for v in change)
    for computed, key in [(lower, "shared_mae_lower"), (more, "shared_list_covers_more"),
                          (equal, "lists_equal"), (fewer, "local_list_covers_more")]:
        check(computed, summary[key], key)
    print(f"Shared vs local models across {len(differences)} authorities: lower MAE in {lower}.")
    print(f"Coverage was higher in {more}, equal in {equal} and lower in {fewer}.")


def break_even(curve, field):
    """Interpolate a zero difference linearly in the logarithm of pool size."""
    for left, right in zip(curve, curve[1:]):
        a, b = float(left[field]), float(right[field])
        if a == 0:
            return int(left["pool_homes"])
        if a * b <= 0:
            x, y = int(left["pool_homes"]), int(right["pool_homes"])
            return x * (y / x) ** (a / (a - b))
    raise ValueError(f"No crossing in the published curve for {field}")


def pool_size(supplement, matched, estimates, low):
    pools = matched_rows((r for r in rows(supplement / "sharing_authority_pools.csv")
                          if r["family"] == "catboost"), matched, "pool sizes")
    curve = sorted((r for r in rows(SHARING / "b_pool_curve.csv") if r["family"] == "catboost"),
                   key=lambda r: int(r["pool_homes"]))
    pool = next(r for r in curve if r["pool_homes"] == "128000")
    local, shared = estimates["catboost_global"], estimates["catboost_shared"]
    mae = weighted_mae(pools, "mae_pool_128000")
    check(mae, pool["mae"], "128,000-home pool")
    added = float(pool["listed_low_minus_local"])
    coverage = 100 * (local.listed_low + added) / low
    check(coverage, pool["coverage"], "128,000-home coverage")
    print(f"\nRandom national pools of 128,000 homes (mean over {pool['replicates']} pools)")
    print(f"MAE {mae:.2f}, coverage {coverage:.1f}%. Retained share of the full pool's gain over local models")
    print(f"MAE {(local.mae - mae) / (local.mae - shared.mae):.0%}, "
          f"coverage {added / (shared.listed_low - local.listed_low):.0%}")
    thresholds = {r["measure"]: r for r in rows(SHARING / "b_pool_break_even.csv") if r["family"] == "catboost"}
    print("Interpolated random pool sizes matching the local models")
    for metric, field in [("MAE", "mae_minus_local"), ("listed later E-G homes", "listed_low_minus_local")]:
        size = break_even(curve, field)
        check(round(size), round(float(thresholds[metric]["break_even_pool_homes"])), metric)
        print(f"{metric}: {size:,.0f} homes")


def equal_coverage(shared, places):
    grid = rows(SHARING / "a3_capacity_curve.csv")
    target = min((r for r in grid if int(r["listed_low_catboost_global"]) >= shared.listed_low),
                 key=lambda r: float(r["capacity_percent"]))
    ref = next(r for r in rows(SHARING / "a3_equal_coverage.csv")
               if r["list"] == "catboost_global" and r["reaches_the_coverage_of"] == "catboost_shared")
    capacity = float(target["capacity_percent"])
    increase = 100 * (int(target["places"]) - places) / places
    check(capacity, ref["capacity_percent"], "Local capacity")
    check(increase, ref["places_difference_percent"], "Additional review places")
    check(places, ref["places_at_10"], "Shared review places")
    check(int(target["places"]), ref["places"], "Local review places")
    print(f"Review places for equal coverage (Table S17): {int(target['places']):,} local vs {places:,} shared")
    print(f"Local capacity matching shared coverage at 10%: {capacity:.1f}% ({increase:.0f}% more places)")


def main():
    verify_files()
    supplement = DATA / "supplementary"
    inventory = rows(supplement / "national_authorities.csv")
    prior = {r["authority"] for r in rows(supplement / "national_authority_differences.csv")
             if r["previously_read"] == "True"}
    matched = {r["authority"] for r in inventory if r["local_model"] == "True" and r["authority"] not in prior}
    counts = [r for r in rows(supplement / "national_screening_by_authority.csv")
              if r["authority"] in matched and primary(r)]
    estimates = national_results(supplement, matched, counts)
    differences = matched_rows(rows(supplement / "sharing_authority_differences.csv"), matched, "differences")
    low, places = total(differences, "later_low"), total(differences, "places")
    for suffix in ("local", "shared"):
        estimate = estimates["catboost_global" if suffix == "local" else "catboost_shared"]
        check(estimate.mae, weighted_mae(differences, "catboost_mae_" + suffix), suffix)
        check(estimate.listed_low, total(differences, "catboost_listed_low_" + suffix), suffix)
    figure = rows(DATA / "figures/figure3.csv")
    intervals = {r["test"]: r for r in figure if r["panel"] == "b"}
    print("CatBoost, 10% review capacity among reassessed homes, later SAP below 55")
    print("Coverage, difference in listed E-G homes and published paired 95% interval")
    registered_tests(supplement, inventory, matched, counts, intervals)
    sharing_results(supplement, matched, estimates, low, places, intervals)
    authority_comparison(differences)
    print(f"\n{len(matched)} matched authorities, {total(differences, 'test_homes'):,} test homes")
    print(f"{'Strategy':22s}  {'MAE (SAP points)':>16s}  {'Coverage':>9s}")
    models = {"Shared model": "shared", "Without own records": "pooled_without", "Regional model": "regional",
              "Local model": "global", "Type weights": "partial", "Nearest stock": "donor_nearest",
              "Largest in region": "donor_region", "Largest overall": "donor_largest", "Earlier rating": "carry_sap"}
    plotted = {r["row"]: r for r in figure if r["panel"] == "a"}
    for label, arm in list(models.items()) + [("Separate by type", "separate")]:
        estimate = estimates[arm if arm == "carry_sap" else "catboost_" + arm]
        percent = 100 * estimate.listed_low / low
        if label in models:
            check(estimate.mae, plotted[label]["mae"], label)
            check(percent, plotted[label]["coverage_percent"], label)
        print(f"{label:22s}  {estimate.mae:16.2f}  {percent:8.1f}%")
    print("The pool excluding own records and the regional model use published totals.")
    print("Other coverage values sum authority counts.")
    pool_size(supplement, matched, estimates, low)
    equal_coverage(estimates["catboost_shared"], places)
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

