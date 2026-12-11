"""Descriptive manuscript summaries from the Paper 4 predictions, timings and aggregates."""
from pathlib import Path
import json

import pandas as pd
import pyarrow.parquet as pq

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling.paper1_bands import rating


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/paper4_segment_pooling_20261114"
EXTERNAL = ROOT / "outputs/paper4_external_20261119"
OUT = ROOT / "outputs/paper4_urban_comments_20261119"
AUTHORITY = {"E06000023_Bristol": "Bristol", "E08000003_Manchester": "Manchester",
             "E08000012_Liverpool": "Liverpool", "E08000025_Birmingham": "Birmingham",
             "E08000029_Solihull": "Solihull"}
NEW_CITIES = {"E08000035": "Leeds", "E06000043": "Brighton and Hove"}
ARMS = {"Separate": "T|P_0", "Chosen weight": "T|P_w*"}
MODELS = {"Earlier SAP": "carry_sap", "Stock-wide": "catboost_global", "Chosen weight": "catboost_partial"}


def checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Input fingerprint changed: {path}")
    return path


def turnover(prediction_path, cohorts):
    columns = ["city", "split_row_id", "column", "prediction"]
    table = pq.read_table(prediction_path, columns=columns, filters=[
        ("city", "in", list(AUTHORITY)), ("target", "=", "SAP"), ("family", "=", "catboost"),
        ("column", "in", ["G", *ARMS.values()])]).to_pandas()
    estimates = table.pivot(index=["city", "split_row_id"], columns="column", values="prediction")
    records = []
    for city, name in AUTHORITY.items():
        city_rows = estimates.loc[city]
        base = city_rows["G"]
        fallback = city_rows["T|P_0"].isna()
        cohort = cohorts.loc[city]
        assert base.notna().all() and len(base) == cohort.dwellings
        assert fallback.equals(city_rows["T|P_w*"].isna()) and fallback.sum() == round(cohort.fallback_T * len(base))
        original = rating(base) < 69
        for label, column in ARMS.items():
            alt = rating(city_rows[column].fillna(base)) < 69
            entered = int((alt & ~original).sum())
            left = int((original & ~alt).sum())
            assert alt.sum() - original.sum() == entered - left
            records.append(dict(city=name, strategy=label, dwellings=len(base), fallback=int(fallback.sum()),
                                stock_below=int(original.sum()), alternative_below=int(alt.sum()),
                                entered=entered, left=left, changed=entered + left))
    city_data = pd.DataFrame(records)
    total = city_data.drop(columns="city").groupby("strategy", sort=False, as_index=False).sum()
    total.insert(0, "city", "Five authorities")
    assert total.dwellings.eq(44893).all() and total.fallback.eq(1008).all()
    return pd.concat([city_data, total], ignore_index=True)


def costs(index, weights):
    grids = index.query("family == 'catboost' and target == 'SAP'")
    chosen = weights.query("family == 'catboost' and target == 'SAP' and scheme == 'T'")
    records = []
    for city, name in AUTHORITY.items():
        local = grids.loc[grids.city.eq(city)]
        global_fit = local.loc[local.arm.eq("G")]
        separate = local.query("scheme == 'T' and arm == 'P_0'")
        selected = chosen.loc[chosen.city.eq(city)]
        weighted = local.query("scheme == 'T' and arm.str.startswith('P_')", engine="python").merge(
            selected, left_on=["segment", "w"], right_on=["segment", "w_star"], validate="one_to_one")
        assert len(global_fit) == 1 and 0 < len(separate) == len(weighted) == len(selected)
        row = {"city": name}
        for label, parts in (("stock", [global_fit]), ("separate", [global_fit, separate]),
                             ("chosen", [global_fit, weighted])):
            fits = pd.concat(parts)
            assert fits.key.is_unique and fits.derived_from.isna().all() and fits.seconds.gt(0).all()
            row[label + "_grids"] = len(fits)
            row[label + "_minutes"] = fits.seconds.sum() / 60
        records.append(row)
    return pd.DataFrame(records)


def external_tables(paths):
    screen = pd.read_csv(paths["results/screening.csv"]).query("stratum == 'all'")
    accuracy = pd.read_csv(paths["results/accuracy.csv"]).query("stratum == 'all'")
    pairs = pd.read_csv(paths["results/paired_comparisons.csv"]).query(
        "stratum == 'all' and capacity_percent == 10 and model == 'catboost_partial'")
    pairs = pairs.loc[pairs.reference.isin(["catboost_global", "carry_sap"])].copy()
    pairs["city"] = pairs.city.map(NEW_CITIES)
    assert len(pairs) == 4 and not pairs.duplicated(["city", "reference"]).any()
    rows = []
    for code, name in NEW_CITIES.items():
        for label, model in MODELS.items():
            s = screen.loc[screen.city.eq(code) & screen.model.eq(model)].set_index("capacity_percent")
            a = accuracy.loc[accuracy.city.eq(code) & accuracy.model.eq(model)].iloc[0]
            assert set(s.index) == {5, 10, 20} and s.dwellings.eq(a.n).all()
            assert (s.found + s.missed == s.low_total).all()
            row = dict(city=name, model=label, dwellings=a.n, buildings=a.buildings,
                       low=s.loc[10, "low_total"], mae=a.mae)
            for share in (5, 10, 20):
                row[f"slots_{share}"] = s.loc[share, "nominated"]
                row[f"found_{share}"] = s.loc[share, "found"]
            rows.append(row)
    return pd.DataFrame(rows), pairs


def latex_table(filename, label, caption, alignment, headers, rows, group_headers=None):
    end = r" \\"
    lines = [r"\begin{table}[!htbp]", r"  \centering", r"  \small",
             r"  \caption{" + caption + "}", r"  \label{tab:si-" + label + "}",
             r"  \begin{tabular}{@{}" + alignment + "@{}}", r"    \toprule"]
    if group_headers:
        lines.extend(group_headers)
    lines.extend(["    " + " & ".join(headers) + end, r"    \midrule"])
    for cells in rows:
        if cells is None:
            lines.append(r"    \addlinespace")
        else:
            assert len(cells) == len(headers)
            lines.append("    " + " & ".join(cells) + end)
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    (OUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def manuscript_tables(turns, timings, external):
    rows = []
    for city, group in turns.groupby("city", sort=False):
        if rows:
            rows.append(None)
        for i, r in enumerate(group.itertuples()):
            numbers = [r.stock_below, r.alternative_below, r.entered, r.left, r.changed]
            rows.append([city if i == 0 else "", r.strategy, *[f"{n:,}" for n in numbers]])
    latex_table("below_c_membership.tex", "band-turnover",
                "Dwellings predicted below band C by stock-wide and property-type CatBoost. "
                "Entered and left are relative to stock-wide membership. Changed is their sum. "
                "The five-city total includes every fallback dwelling.",
                "llrrrrr", ["Authority", "Type strategy", "Stock-wide", "By type", "Entered", "Left", "Changed"], rows)
    rows = []
    for r in timings.itertuples():
        rows.append([r.city, str(r.stock_grids), f"{r.stock_minutes:.2f}", str(r.separate_grids),
                     f"{r.separate_minutes:.2f}", str(r.chosen_grids), f"{r.chosen_minutes:.2f}"])
    latex_table("final_fit_cost.tex", "fit-cost",
                "Number of final 16-core CatBoost tuning grids and summed fit-minutes by authority. "
                "Each pair of columns gives the number of grids and the minutes for one strategy. "
                "Both type-specific strategies retain the stock-wide fallback model.",
                "lrrrrrr", ["Authority", "Grids", "Min", "Grids", "Min", "Grids", "Min"], rows,
                [r"    & \multicolumn{2}{c}{Stock-wide} & \multicolumn{2}{c}{Separate} & \multicolumn{2}{c}{Chosen weight} \\",
                 r"    \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"])
    rows = []
    for city, group in external.groupby("city", sort=False):
        if rows:
            rows.append(None)
        for i, r in enumerate(group.itertuples()):
            rows.append([city if i == 0 else "", r.model, str(r.found_5), str(r.found_10), str(r.found_20),
                         f"{100*r.found_10/r.slots_10:.1f}", f"{100*r.found_10/r.low:.1f}", f"{r.mae:.2f}"])
    latex_table("reassessment_screening.tex", "reassessment",
                r"Homes later rated E--G found when reviewing the lowest-scoring 5\%, 10\% or 20\% of each reassessment cohort. "
                r"Leeds had 241, 483 and 966 places at the three capacities and 203 E--G homes. "
                r"Brighton and Hove had 99, 199 and 398 places and 113 E--G homes. "
                r"Precision and recall are percentages at 10\% capacity. MAE is in SAP points over all eligible dwellings.",
                "llrrrrrr", ["Authority", "Method", r"5\%", r"10\%", r"20\%", "Precision", "Recall", "MAE"], rows)


def main():
    freeze_path = checked(STUDY / "freeze/freeze.json", "ae4ccb131617d7c000fdfaae32c5e081ac092441dd9e4645498119242b4aa1b4")
    frozen = json.loads(freeze_path.read_text())["files"]
    files = {n: checked(STUDY / n, frozen[n]) for n in
             ["freeze/confirmation_predictions.parquet", "final/arm_index.csv", "rule/w_star.csv"]}
    report = json.loads((STUDY / "confirmation_report/manifest.json").read_text())["outputs"]
    for n in ["confirmation_sets.csv", "segment_cells.csv"]:
        files[n] = checked(STUDY / "confirmation_report" / n, report[n])
    x3 = "explore/x3_city_pooling.csv"
    si = json.loads((ROOT / "outputs/paper4_si_20261116/manifest.json").read_text(encoding="utf-8"))["inputs"]
    files[x3] = checked(STUDY / x3, si[x3])
    recorded = {line.split()[1]: line.split()[0] for line in (EXTERNAL / "core_results.sha256").read_text().splitlines()}
    for n in ["results/screening.csv", "results/paired_comparisons.csv", "results/accuracy.csv", "results/external_rule.csv"]:
        files[n] = checked(EXTERNAL / n, recorded[n])
    cohorts = pd.read_csv(files["confirmation_sets.csv"]).set_index("city")
    turns = turnover(files["freeze/confirmation_predictions.parquet"], cohorts)
    timings = costs(pd.read_csv(files["final/arm_index.csv"]), pd.read_csv(files["rule/w_star.csv"]))
    cells = pd.read_csv(files["segment_cells.csv"])
    cells = cells.loc[cells.city.isin(AUTHORITY) & cells.family.eq("catboost") & cells.target.eq("SAP")
                      & ((cells.scheme.eq("T") & cells.segment.eq("Maisonette")) |
                         (cells.scheme.eq("A") & cells.segment.eq("Before 1900")))]
    regional = pd.read_csv(files[x3]).query("family in ['random_forest', 'xgboost', 'catboost']").copy()
    assert regional.groupby("target").size().eq(18).all() and regional.dwellings.eq(20000).all()
    regional["matched_minus_own"] = regional.size_match_minus_pooled - regional.own_minus_pooled
    external, pairs = external_tables(files)
    outputs = {"below_c_membership": turns, "final_fit_cost": timings,
               "housing_group_errors": cells[["city", "scheme", "segment", "dwellings", "share", "net"]],
               "six_city_development": regional, "reassessment_screening": external,
               "reassessment_paired": pairs}
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, data in outputs.items():
        data.to_csv(OUT / f"{stem}.csv", index=False)
    manuscript_tables(turns, timings, external)
    manifest = {"purpose": "Post-unsealing manuscript summaries; no new access to observed dwelling ratings",
                "inputs": {str(p.relative_to(ROOT).as_posix()): sha256_file(p) for p in [freeze_path, *files.values()]},
                "outputs": {f"{s}.csv": sha256_file(OUT / f"{s}.csv") for s in outputs}}
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(turns.to_string(index=False))
    print(timings.round(2).to_string(index=False))
    print(cells[["city", "segment", "dwellings", "net"]].to_string(index=False))


if __name__ == "__main__":
    main()
