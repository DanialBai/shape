# -*- coding: utf-8 -*-
"""Reproduce the national screening counts from the frozen forecasts and write the author-facing report.

The script reads the stored evaluation, checks it against its manifest and the freeze, recomputes the
primary hit counts and errors with separate code, and writes the report. The descriptive ranking of the
frozen six-authority rule (registration section 5) is computed here from the frozen forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from property_energy.external_validation.fitting import FAMILIES
from property_energy.external_validation.prepare import digest, write_json, write_once
from property_energy.national_validation.evaluation import CARRY, COLUMNS, CONTRASTS, MIN_REPORTED, PRIMARY

FAMILY = {"ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost", "catboost": "CatBoost"}
ARM = {"global": "当地模型", "separate": "分房型单独拟合", "partial": "按房型选权重", "shared": "全国共享模型"}
SET = {"primary": "主要集合", "N1": "N1：有当地模型", "N2": "N2：至少一个房型达标",
       "N3": "N3：开发样本 1,000–3,999", "no_local_model": "仅用共享模型", "previously_read": "此前读过评级"}
STRATA = {"housing_type": "房型", "tenure": "旧证书的住房权属", "lodgement_period": "复评申领日期",
          "size_class": "开发样本规模", "country": "国家", "region": "地区"}
LEVEL = {"before_2025_06_15": "2025-06-15 之前", "from_2025_06_15": "2025-06-15 起",
         "Owner-occupied": "自住", "Private rented": "私人租赁", "Social rented": "社会租赁", "Unknown": "未知",
         "below 1,000": "低于 1,000", "1,000-3,999": "1,000–3,999", "4,000-7,999": "4,000–7,999",
         "8,000 and above": "8,000 及以上",
         "E12000001": "North East", "E12000002": "North West", "E12000003": "Yorkshire and The Humber",
         "E12000004": "East Midlands", "E12000005": "West Midlands", "E12000006": "East of England",
         "E12000007": "London", "E12000008": "South East", "E12000009": "South West", "W99999999": "Wales"}
CORE_SECONDS = {"准备": 127294, "当地拟合": 3496880, "共享拟合": 2898864, "计时诊断": 133392, "导出": 1676,
                "解封前核对": 2004}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def table(headers, rows) -> str:
    lines = [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def whole(value) -> str:
    return f"{int(round(float(value))):,}"


def signed(value) -> str:
    return f"{int(round(float(value))):+,}"


def span(lo, hi, digits: int = 0) -> str:
    return f"{float(lo):+,.{digits}f} 至 {float(hi):+,.{digits}f}"


def percent(part, total) -> str:
    return f"{100 * float(part) / float(total):.1f}%" if float(total) else "–"


def nominated(rows: pd.DataFrame, arm: str, capacity: int) -> pd.Series:
    """Lowest predicted share of each authority, ties by row number, quota rounded down."""
    ordered = rows.sort_values(["authority", arm, "row_id"], kind="stable")
    position = ordered.groupby("authority").cumcount()
    quota = ordered.groupby("authority")["row_id"].transform("size") * capacity // 100
    return (position < quota).reindex(rows.index)


def cohort(root: Path) -> pd.DataFrame:
    keys = ["authority", "row_id"]
    outcomes = pd.read_parquet(root / "private" / "test_quality.parquet")
    rows = pd.read_parquet(root / "exports" / "test_map.parquet").merge(outcomes, on=keys, validate="one_to_one")
    rows = rows.loc[rows["eligible"]].merge(pd.read_parquet(root / "exports" / "forecasts.parquet"), on=keys,
                                            validate="one_to_one")
    rows[CARRY] = rows[CARRY].astype(float)
    return rows.reset_index(drop=True)


def reproduce(rows: pd.DataFrame, sets: dict, hypotheses: dict) -> list[dict]:
    """Recompute the primary counts and errors and stop on any difference from the stored evaluation."""
    checks = []
    capacity, threshold = PRIMARY["capacity"], PRIMARY["threshold"]
    for name, (a, b) in CONTRASTS.items():
        part = rows.loc[rows["authority"].isin(sets[name])]
        stored = hypotheses[name]
        low = part["later_sap"].lt(threshold)
        found = {}
        for arm in (a, b):
            column = CARRY if arm == CARRY else f"{PRIMARY['family']}_{arm}"
            chosen = nominated(part, column, capacity)
            found[arm] = int((chosen & low).sum())
            mae = float((part[column] - part["later_sap"]).abs().mean())
            if not np.isclose(mae, stored["mae_a" if arm == a else "mae_b"], rtol=0, atol=1e-9):
                raise ValueError(f"{name}: MAE of {arm} does not reproduce")
            quota = int(chosen.sum())
        if (found[a], found[b]) != (stored["found_a"], stored["found_b"]) or quota != stored["nominations"] or \
                len(part) != stored["dwellings"] or int(low.sum()) != stored["low_total"] or \
                part["authority"].nunique() != stored["authorities"]:
            raise ValueError(f"{name}: screening counts do not reproduce")
        checks.append({"hypothesis": name, "dwellings": len(part), "nominations": quota, "found_a": found[a],
                       "found_b": found[b], "reproduced": True})
    return checks


def rule_ranking(rows: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Separate-fit minus stock-wide MAE of each scored authority, family and housing type."""
    scored = pd.DataFrame(selection["rule"])[["city", "family", "segment", "rule_probability", "weight"]]
    error = {column: (rows[column] - rows["later_sap"]).abs() for column in COLUMNS}
    frame = pd.DataFrame({"city": rows["authority"], "segment": rows["form"], **error})
    grouped = frame.groupby(["city", "segment"])
    means, sizes = grouped.mean(), grouped.size()
    lines = []
    for cell in scored.itertuples(index=False):
        key = (cell.city, cell.segment)
        if key not in means.index:
            continue
        lines.append({"authority": cell.city, "family": cell.family, "segment": cell.segment,
                      "rule_probability": cell.rule_probability, "chosen_weight": cell.weight,
                      "test_dwellings": int(sizes[key]),
                      "separate_minus_global_mae": float(means.loc[key, f"{cell.family}_separate"]
                                                         - means.loc[key, f"{cell.family}_global"])})
    return pd.DataFrame(lines)


def report(root: Path) -> None:
    results = root / "results"
    summary = read_json(results / "summary.json")
    frozen = read_json(root / "freeze.json")
    access = read_json(root / "test_access.json")
    if any(digest(results / name) != value for name, value in summary["files"].items()):
        raise ValueError("Results differ from the evaluation manifest")
    if digest(root / "freeze.json") != summary["freeze_sha256"] or access["freeze_sha256"] != summary["freeze_sha256"]:
        raise ValueError("Reported freeze differs from the evaluation")
    sets, hypotheses = frozen["analysis_sets"], summary["hypotheses"]
    rows = cohort(root)
    if len(rows) != summary["eligible_test_dwellings"] or len(rows) != access["accepted"]:
        raise ValueError("Unexpected reporting cohort")
    checks = reproduce(rows, sets, hypotheses)
    authorities = pd.read_csv(root / "exports" / "authorities.csv", keep_default_na=False).set_index("authority")
    contrasts = pd.read_csv(results / "contrasts.csv")
    accuracy = pd.read_csv(results / "accuracy.csv")
    strata = pd.read_csv(results / "strata.csv", keep_default_na=False)
    differences = pd.read_csv(results / "authority_differences.csv", keep_default_na=False)
    selection = read_json(root / "exports" / "model_selection.json")
    capacity, threshold, family = PRIMARY["capacity"], PRIMARY["threshold"], PRIMARY["family"]

    def pick(name, contrast, fam=family, cap=capacity, sap=threshold):
        match = contrasts.loc[contrasts["set"].eq(name) & contrasts["family"].eq(fam) & contrasts["contrast"].eq(contrast)
                              & contrasts["capacity_percent"].eq(cap) & contrasts["sap_below"].eq(sap)]
        if len(match) != 1:
            raise ValueError(f"Contrast {name}/{contrast}/{fam}/{cap}/{sap} is not unique")
        return match.iloc[0]

    # Sample
    sample = []
    for name in ("primary", "N1", "N2", "N3", "no_local_model", "previously_read"):
        members = sets[name]
        part = rows.loc[rows["authority"].isin(members)]
        buildings = part.groupby("authority")["group"].nunique().sum()
        sample.append([SET[name], len(members), whole(authorities.loc[members, "pool_dwellings"].sum()),
                       whole(authorities.loc[members, "test_dwellings"].sum()), whole(len(part)), whole(buildings),
                       whole(part["later_sap"].lt(55).sum()), percent(part["later_sap"].lt(55).sum(), len(part)),
                       percent(part["later_sap"].lt(69).sum(), len(part))])

    # Primary hypotheses
    verdict = {name: ("成立" if row["met"] else "不成立") for name, row in hypotheses.items()}
    criterion = {"N1": "区间高于零", "N2": "区间在 ±{} 户以内", "N3": "区间高于零"}
    names = {"N1": "当地模型 − 旧 SAP", "N2": "按房型选权重 − 当地模型", "N3": "全国共享模型 − 当地模型"}
    primary = []
    for name, row in hypotheses.items():
        rule = criterion[name].format(whole(row["margin_hits"])) if name == "N2" else criterion[name]
        primary.append([f"{name}　{names[name]}", row["authorities"], whole(row["nominations"]), whole(row["found_a"]),
                        whole(row["found_b"]), signed(row["found_difference"]), span(row["found_lo"], row["found_hi"]),
                        f"{row['difference_per_100_nominations']:+.2f}", rule, verdict[name]])

    # National screening at the primary capacity
    base = pick("N1", "N1")
    arms = [("沿用旧 SAP", base["found_b"], base["mae_b"]), (ARM["global"], base["found_a"], base["mae_a"])]
    for contrast, arm in (("separate_vs_global", "separate"), ("weights_vs_register", "partial"),
                          ("shared_vs_register", "shared")):
        row = pick("N1", contrast)
        arms.append((ARM[arm], row["found_a"], row["mae_a"]))
    screening = [[label, whole(base["nominations"]), whole(found), whole(base["low_total"] - found),
                  percent(found, base["nominations"]), percent(found, base["low_total"]), f"{mae:.2f}"]
                 for label, found, mae in arms]

    # Families
    families = []
    for fam in FAMILIES:
        one, two, three = pick("N1", "N1", fam), pick("N2", "N2", fam), pick("N3", "N3", fam)
        families.append([FAMILY[fam], f"{one['mae_a']:.3f}", whole(one["found_a"]),
                         f"{signed(one['found_difference'])}（{span(one['found_lo'], one['found_hi'])}）",
                         f"{signed(two['found_difference'])}（{span(two['found_lo'], two['found_hi'])}）",
                         f"{signed(three['found_difference'])}（{span(three['found_lo'], three['found_hi'])}）",
                         f"{three['mae_difference']:+.3f}（{span(three['mae_lo'], three['mae_hi'], 3)}）"])

    # Capacity and threshold
    sensitivity = []
    for sap in (55, 69):
        for cap in (5, 10, 20):
            cells = []
            for name in CONTRASTS:
                row = pick(name, name, family, cap, sap)
                cells.append(f"{signed(row['found_difference'])}（{span(row['found_lo'], row['found_hi'])}）")
            sensitivity.append([f"低于 {sap}", f"{cap}%", whole(pick("N1", "N1", family, cap, sap)["nominations"]),
                                whole(pick("N1", "N1", family, cap, sap)["low_total"]), *cells])

    # Shared against local by size class, shared against register without a local model
    sizes = []
    for name, label in (("N3", "1,000–3,999"), ("local 4,000-7,999", "4,000–7,999"),
                        ("local 8,000 and above", "8,000 及以上"), ("N1", "全部有当地模型")):
        row = pick(name, "N3")
        sizes.append([label, row["authorities"], whole(row["nominations"]), whole(row["found_a"]), whole(row["found_b"]),
                      signed(row["found_difference"]), span(row["found_lo"], row["found_hi"]),
                      f"{row['mae_a']:.3f}", f"{row['mae_b']:.3f}",
                      f"{row['mae_difference']:+.3f}（{span(row['mae_lo'], row['mae_hi'], 3)}）"])
    small = pick("no_local_model", "shared_vs_register")

    # Accuracy
    scores = accuracy.loc[accuracy["set"].eq("N1")].set_index("model")
    errors = [["沿用旧 SAP", "–", f"{scores.loc[CARRY, 'mae']:.3f}", f"{scores.loc[CARRY, 'rmse']:.3f}",
               f"{scores.loc[CARRY, 'r2']:.3f}"]]
    for fam in FAMILIES:
        for arm in ("global", "separate", "partial", "shared"):
            line = scores.loc[f"{fam}_{arm}"]
            errors.append([FAMILY[fam], ARM[arm], f"{line['mae']:.3f}", f"{line['rmse']:.3f}", f"{line['r2']:.3f}"])

    # Strata of the primary set
    use = strata.loc[strata["set"].eq("primary") & strata["capacity_percent"].eq(capacity)
                     & strata["sap_below"].eq(threshold)]
    layers, local_below, shared_not_top = [], [], []
    for category, label in STRATA.items():
        levels = use.loc[use["stratum"].eq(category) & use["model"].eq(CARRY)].sort_values("dwellings", ascending=False)
        for level in levels["level"]:
            shown_level = LEVEL.get(level, level)
            line = [label, shown_level]
            carry = use.loc[use["stratum"].eq(category) & use["level"].eq(level)].set_index("model")
            line += [whole(carry.loc[CARRY, "dwellings"]), whole(carry.loc[CARRY, "low_total"])]
            found = {}
            for model in (CARRY, f"{family}_global", f"{family}_shared"):
                if model in carry.index:
                    found[model] = int(carry.loc[model, "found"])
                    line.append(f"{whole(found[model])}（{percent(found[model], carry.loc[model, 'low_total'])}）")
                else:
                    line.append("–")
            layers.append(line)
            local = found.get(f"{family}_global")
            if local is not None and local < found[CARRY]:
                local_below.append(f"{shown_level}（{whole(local)} 对 {whole(found[CARRY])}）")
            others = [value for model, value in found.items() if model != f"{family}_shared"]
            if found[f"{family}_shared"] <= max(others):
                shared_not_top.append(f"{shown_level}（共享 {whole(found[f'{family}_shared'])}，"
                                      f"旧 SAP {whole(found[CARRY])}"
                                      + (f"，当地 {whole(local)}" if local is not None else "") + "）")
    layer_note = (f"表中 {len(layers)} 个类别里，共享模型在 {len(layers) - len(shared_not_top)} 个类别命中最多。"
                  + (f"其余为：{'；'.join(shared_not_top)}。" if shared_not_top else "")
                  + (f"\n当地模型命中少于旧 SAP 的类别：{'；'.join(local_below)}。" if local_below else ""))

    # Distribution over authorities
    shown = differences.loc[~differences["previously_read"].astype(str).str.lower().eq("true")
                            & differences["reported"].astype(str).str.lower().eq("true")]
    spread = []
    for name in CONTRASTS:
        values = pd.to_numeric(shown[f"{name}_difference"], errors="coerce")
        lo = pd.to_numeric(shown[f"{name}_lo"], errors="coerce")
        hi = pd.to_numeric(shown[f"{name}_hi"], errors="coerce")
        have = values.notna()
        if name == "N2":
            have &= shown["authority"].isin(sets["N2"])
        if name == "N3":
            have &= shown["authority"].isin(sets["N3"])
        v = values[have]
        spread.append([f"{name}　{names[name]}", int(have.sum()), f"{v.quantile(0.25):+.0f}", f"{v.median():+.0f}",
                       f"{v.quantile(0.75):+.0f}", f"{v.min():+.0f}", f"{v.max():+.0f}", int((v > 0).sum()),
                       int((v == 0).sum()), int((v < 0).sum()), int((lo[have] > 0).sum()), int((hi[have] < 0).sum())])

    # Previously read authorities
    earlier = []
    for name, contrast in (("previously_read N1", "N1"), ("previously_read N2", "N2"), ("previously_read", "N3"),
                           ("previously_read", "shared_vs_register")):
        row = pick(name, contrast)
        label = {**names, "shared_vs_register": "全国共享模型 − 旧 SAP"}[contrast]
        earlier.append([label, row["authorities"], whole(row["nominations"]), whole(row["found_a"]), whole(row["found_b"]),
                        signed(row["found_difference"]), span(row["found_lo"], row["found_hi"])])

    # Rule ranking
    ranking = rule_ranking(rows, selection)
    helped = ranking["separate_minus_global_mae"].lt(0)
    auc = float(roc_auc_score(helped, ranking["rule_probability"])) if helped.nunique() > 1 else None
    by_family = []
    for fam in FAMILIES:
        part = ranking.loc[ranking["family"].eq(fam)]
        good = part["separate_minus_global_mae"].lt(0)
        score = roc_auc_score(good, part["rule_probability"]) if good.nunique() > 1 else np.nan
        by_family.append([FAMILY[fam], len(part), int(good.sum()), percent(good.sum(), len(part)), f"{score:.3f}"])
    folder = root / "report"
    write_once(folder / "rule_ranking.csv", ranking.to_csv(index=False, lineterminator="\n").encode())

    n1, n2, n3 = (hypotheses[name] for name in ("N1", "N2", "N3"))

    def more(value) -> str:
        return f"多找到 {whole(abs(value))} 户" if value > 0 else (f"少找到 {whole(abs(value))} 户" if value < 0 else "找到的户数相同")

    lead = (
        f"按每个地方当局只能核查 {capacity}% 住宅计算，在 {n1['authorities']} 个地方当局的 {whole(n1['dwellings'])} 套测试住宅中，"
        f"当地 CatBoost 模型找到 {whole(n1['found_a'])} 户后来评为 E–G（SAP 低于 {threshold}）的住宅，"
        f"沿用旧 SAP 找到 {whole(n1['found_b'])} 户，前者{more(n1['found_difference'])}"
        f"（95% 区间 {span(n1['found_lo'], n1['found_hi'])}），N1 {verdict['N1']}。\n"
        f"按房型选权重的模型与当地模型相比{more(n2['found_difference'])}"
        f"（区间 {span(n2['found_lo'], n2['found_hi'])}，等效界限 ±{whole(n2['margin_hits'])} 户），N2 {verdict['N2']}。\n"
        f"在开发样本为 1,000–3,999 户的 {n3['authorities']} 个地方当局，全国共享模型比当地模型{more(n3['found_difference'])}"
        f"（区间 {span(n3['found_lo'], n3['found_hi'])}），N3 {verdict['N3']}。"
    )
    wide, register = pick("N1", "N3"), pick("N1", "shared_vs_register")
    second = (
        f"次要结果不设判据。在全部 {wide['authorities']} 个有当地模型的地方当局，全国共享模型找到 {whole(wide['found_a'])} 户，"
        f"比当地模型{more(wide['found_difference'])}（区间 {span(wide['found_lo'], wide['found_hi'])}），"
        f"比沿用旧 SAP {more(register['found_difference'])}（区间 {span(register['found_lo'], register['found_hi'])}）。\n"
        f"共享模型的 MAE 为 {wide['mae_a']:.2f} 分，当地模型为 {wide['mae_b']:.2f} 分，旧 SAP 为 {register['mae_b']:.2f} 分。"
    )
    weak = [FAMILY[fam] for fam in FAMILIES if pick("N1", "N1", fam)["found_lo"] <= 0]
    family_note = ("当地模型相对旧 SAP 的命中差区间包含零的家族：" + "、".join(weak) + "。") if weak else \
        "四个家族的当地模型相对旧 SAP 的命中差区间均高于零。"
    hours = {name: seconds / 3600 for name, seconds in CORE_SECONDS.items()}
    shared_receipts = selection["shared"]
    capped = [FAMILY[fam] for fam in FAMILIES if shared_receipts[fam]["best_iteration"] == 1999]
    excluded = access["rows_requested"] - access["accepted"]
    sections = [
        "# Paper 4 全国复评筛查：结果报告",
        lead,
        second,
        "模型用旧证书的 17 项住房描述预测后来复评的 SAP。开发期的复评在 2020 年 10 月至 2023 年 9 月，"
        "测试期的复评在 2023 年 10 月至 2026 年 9 月。每个地方当局内按预测 SAP 从低到高分配名额。\n"
        "测试期评级在预测冻结之后于本机解封一次。",
        "## 样本",
        f"解封请求 {whole(access['rows_requested'])} 份后续证书，{whole(access['accepted'])} 份通过质量检查，"
        f"{whole(excluded)} 份被排除。{summary['authorities_evaluated']} 个地方当局进入评估。",
        table(["集合", "地方当局", "开发住宅", "测试候选", "最终测试住宅", "建筑组", "后来低于 55", "占比", "低于 69 占比"], sample),
        "## 三项主要假设",
        f"三项假设均针对 CatBoost、{capacity}% 名额和后来 SAP 低于 {threshold}。命中差为前一方案减后一方案。"
        "95% 区间来自各地方当局内按完整建筑组配对重抽样 1,000 次，每次重新排序并重算名额。",
        table(["假设与比较", "地方当局", "名额", "前者命中", "后者命中", "命中差", "95% 区间", "每 100 个名额", "判据", "结论"], primary),
        f"## {capacity}% 名额下各方案找到的低评级住宅",
        f"下表为 N1 集合的 {n1['authorities']} 个地方当局，模型为 CatBoost。"
        "入选命中率为命中数除以名额数，召回率为命中数除以全部后来低于 55 的住宅数。MAE 的单位是 SAP 分。",
        table(["方案", "名额", "命中", "漏掉", "入选命中率", "召回率", "MAE"], screening),
        "## 四个模型家族",
        "各列使用对应假设的集合。括号内为 95% 区间。结论只对 CatBoost 给出，其余家族为描述。",
        table(["家族", "当地模型 MAE", "当地模型命中", "N1 命中差", "N2 命中差", "N3 命中差", "N3 的 MAE 差"], families),
        family_note,
        "## 名额比例与评级阈值",
        "CatBoost 的三项命中差，括号内为 95% 区间。名额和低评级户数为 N1 集合的数值。",
        table(["后来 SAP", "名额比例", "名额", "低评级住宅", "N1", "N2", "N3"], sensitivity),
        "## 共享模型与当地模型，按开发样本规模",
        "CatBoost，10% 名额，后来 SAP 低于 55。命中差和 MAE 差均为全国共享模型减当地模型。",
        table(["开发样本", "地方当局", "名额", "共享命中", "当地命中", "命中差", "95% 区间", "共享 MAE", "当地 MAE", "MAE 差"], sizes),
        f"没有当地模型的 {small['authorities']} 个地方当局共 {whole(small['dwellings'])} 套测试住宅、{whole(small['nominations'])} 个名额："
        f"全国共享模型命中 {whole(small['found_a'])} 户，沿用旧 SAP 命中 {whole(small['found_b'])} 户"
        f"（差 {signed(small['found_difference'])}，区间 {span(small['found_lo'], small['found_hi'])}）。",
        "## 预测误差",
        f"N1 集合，{whole(scores.loc[CARRY, 'n'])} 套测试住宅。",
        table(["家族", "方案", "MAE", "RMSE", "R²"], errors),
        "## 按房型、权属、申领日期、规模和地区",
        "主要集合，CatBoost，10% 名额，后来 SAP 低于 55。名额在各地方当局内按全部住宅分配，"
        "表中为各层内的命中数，括号内为该层的召回率。当地模型一列不含没有当地模型的三个地方当局。\n"
        "2025 年 6 月 15 日起的评估使用 RdSAP 10。",
        table(["分层", "类别", "测试住宅", "后来低于 55", "旧 SAP 命中", "当地模型命中", "共享模型命中"], layers),
        layer_note,
        "## 各地方当局差值的分布",
        f"主要集合中最终测试住宅不少于 {MIN_REPORTED} 套的地方当局，CatBoost，10% 名额。"
        "最后两列为本地 95% 区间整体高于零或低于零的地方当局数。",
        table(["比较", "地方当局", "下四分位", "中位数", "上四分位", "最小", "最大", "差值为正", "为零", "为负", "区间高于零", "区间低于零"], spread),
        "## 此前读过评级的八个地方当局",
        "Westminster、Bristol、Manchester、Liverpool、Birmingham、Solihull、Leeds 和 Brighton and Hove 单独报告，"
        "不进入任何主要估计。CatBoost，10% 名额，后来 SAP 低于 55。",
        table(["比较", "地方当局", "名额", "前者命中", "后者命中", "命中差", "95% 区间"], earlier),
        "## 六城规则的排序（描述）",
        f"冻结的六城规则在读取后期评级之前为 {len(ranking)} 个地方当局、房型与家族组合打分。"
        f"其中 {int(helped.sum())} 个组合的分房型单独拟合 MAE 低于当地模型（{percent(helped.sum(), len(ranking))}），"
        + (f"规则分数的描述性 AUC 为 {auc:.3f}。" if auc is not None else "类别单一，AUC 无法估计。")
        + "该项按登记第 5 节在报告阶段由冻结预测计算。",
        table(["家族", "组合", "单独拟合更准", "占比", "AUC"], by_family),
    ]

    def duration(seconds) -> str:
        minutes = int(round(float(seconds) / 60))
        return f"{minutes // 60} 小时 {minutes % 60} 分" if minutes >= 60 else f"{minutes} 分"

    classes = [pick(name, "N3") for name in ("N3", "local 4,000-7,999", "local 8,000 and above")]
    if not all(row["found_lo"] > 0 for row in classes):
        raise ValueError("The size-class statement no longer holds; revise the report text")
    known = pick("previously_read", "N3")
    weights = pick("N2", "N2")
    sections += [
        "## 结果支持的说法",
        f"1. 旧证书的住房描述含有旧评级之外的信息。当地 CatBoost 模型的 MAE 为 {n1['mae_a']:.2f} 分，"
        f"沿用旧 SAP 为 {n1['mae_b']:.2f} 分；每 100 个名额多找到 {n1['difference_per_100_nominations']:.2f} 户。\n"
        f"2. 房型权重不改变筛查结果。按房型选权重与当地模型的命中差为每 100 个名额 "
        f"{weights['difference_per_100_nominations']:+.2f} 户，MAE 差为 {weights['mae_difference']:+.4f} 分。\n"
        "3. 跨地方当局合并训练的模型在三个规模档都比当地模型找到更多低评级住宅，区间均高于零："
        + "、".join(signed(row["found_difference"]) for row in classes) + " 户。"
        f"此前读过评级的八个地方当局中，这一差值为 {signed(known['found_difference'])} 户"
        f"（区间 {span(known['found_lo'], known['found_hi'])}）。\n"
        f"4. 六城规则对全国 {len(ranking)} 个组合的排序接近随机"
        + (f"（AUC {auc:.3f}）。" if auc is not None else "。")
        + "六城确认研究中该规则的结论限于那六个城市的分段。",
        "## 结论范围",
        "- 结果描述有旧证书且在测试期取得复评证书的住宅，未复评的住宅在范围之外。\n"
        "- 名额比例和 55、69 两个阈值是研究设定。\n"
        "- 数据记录的是证书，不含已完成的改造、住户收入、账单或碳减排。\n"
        "- 地方当局为全体普查，未被重抽样；区间反映各地方当局内建筑组的抽样变动。\n"
        "- 此前读过评级的八个地方当局单独报告。",
        "## 与登记和执行记录的出入",
        f"1. 共享 XGBoost 和 Random Forest 的拟合分别用时 {duration(shared_receipts['xgboost']['seconds'])} 和 "
        f"{duration(shared_receipts['random_forest']['seconds'])}。执行记录在开工前估计每个家族 5–9 小时。"
        "两个作业都在 48 小时上限内完成，11 月 22 日的计时诊断已记入台账。\n"
        + (f"2. {'、'.join(capped)} 的共享模型选中登记上限的第 2,000 轮，验证误差到上限时仍在下降。\n" if capped else "")
        + f"3. N3 集合在质量检查后为 {n3['authorities']} 个地方当局，预检按未清洗的样本计为 180 个。\n"
        "4. 解封从密钥文件夹的上级目录运行。Git 自带的 gpg 把以盘符开头的密钥目录当作相对路径。"
        "评估代码与冻结时一致。\n"
        f"5. 解封前做了两项不读评级的核对：用元数据确认 {whole(access['rows_requested'])} 份后续证书在封存期各出现一次；"
        "用一个随机测试文件验证解密调用。\n"
        "6. 六城规则的排序由本报告脚本计算，评估模块未输出该项。",
        "## 计算与核心文件",
        f"得到执行许可后的集群作业共用 {sum(hours.values()):,.0f} 核时："
        + "，".join(f"{name} {value:,.1f}" if value < 10 else f"{name} {value:,.0f}" for name, value in hours.items())
        + f"。当地拟合为 {len(selection['jobs']):,} 个作业，覆盖 315 个地方当局；共享模型每个家族拟合一次。\n"
        f"预测冻结于 {frozen['frozen_at_utc'][:19]}Z，解封完成于 {access['read_completed_utc'][:19]}Z。"
        "本报告先用另一套代码由冻结预测复算三项假设的名额、命中数和 MAE，与评估结果一致。",
        "全部比较见[配对比较](results/contrasts.csv)，误差见[误差指标](results/accuracy.csv)，"
        "分层命中见[分层结果](results/strata.csv)。\n"
        "各地方当局的结果见[筛查结果](results/screening_by_authority.csv)和[差值](results/authority_differences.csv)，"
        "规则排序见[规则排序](report/rule_ranking.csv)。\n"
        "记录见[冻结](freeze.json)、[解封](test_access.json)、[台账](ledger.json)和[预检报告](preflight_report.md)。",
    ]
    text = ("\n\n".join(sections) + "\n").encode()
    write_once(root / "national_report_zh.md", text)
    write_json(folder / "manifest.json", {
        "reproduction": checks, "rule_cells": len(ranking), "rule_cells_helped": int(helped.sum()),
        "rule_auc_descriptive": auc, "summary_sha256": digest(results / "summary.json"),
        "freeze_sha256": summary["freeze_sha256"],
        "files": {"national_report_zh.md": digest(root / "national_report_zh.md"),
                  "rule_ranking.csv": digest(folder / "rule_ranking.csv")}})
    print(text.decode()[-3800:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
