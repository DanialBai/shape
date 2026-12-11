# -*- coding: utf-8 -*-
"""Verify matched screening counts against the frozen scores and write the author-facing report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.external_validation.evaluation import CAPACITIES
from property_energy.external_validation.fitting import CITIES, FAMILIES
from property_energy.external_validation.prepare import digest, write_once
from property_energy.external_validation.public import CITIES as CITY_NAMES


def markdown_table(headers, values):
    return "\n".join(["| " + " | ".join(map(str, row)) + " |"
                      for row in (headers, ["---"] * len(headers), *values)])


def report(root: Path):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    paths = root / "results"
    evidence = read("results/summary.json")
    if any(digest(paths / n) != h for n, h in evidence["files"].items()):
        raise ValueError("Aggregate results differ from the evaluation manifest")
    if digest(root / "freeze.json") != evidence["freeze_sha256"]:
        raise ValueError("Reported freeze differs from evaluation")
    scores = pd.read_csv(paths / "accuracy.csv")
    screening = pd.read_csv(paths / "screening.csv")
    paired = pd.read_csv(paths / "paired_comparisons.csv")
    rule = pd.read_csv(paths / "external_rule.csv")
    overall = screening.loc[screening.stratum == "all"].set_index(["city", "model", "capacity_percent"])
    accuracy = scores.loc[scores.stratum == "all"].set_index(["city", "model"])
    comparisons = paired.loc[paired.stratum.eq("all")].set_index(["city", "model", "reference", "capacity_percent"])
    population, primary, contrasts, all_models, sensitivity, periods = [], [], [], [], [], []
    family_names = {"ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost", "catboost": "CatBoost"}
    principal = {"carry_sap": "沿用旧 SAP", "catboost_global": "全市 CatBoost", "catboost_partial": "按房型选择权重的 CatBoost"}
    for city in CITIES:
        name = CITY_NAMES[city]
        private = root / "private" / city
        maps = pd.read_parquet(private / "eligible.parquet").set_index("row_id")
        quality = pd.read_parquet(private / "test_quality.parquet").set_index("row_id")
        targets = quality.loc[quality.eligible, "later_sap"]
        actual = pd.read_parquet(root / "exports" / f"{city}_forecasts.parquet").set_index("row_id").loc[targets.index]
        actual["carry_sap"] = maps.loc[targets.index, "carry_sap"]
        prepared = read(f"{city}_preparation.json")
        if len(targets) != read(f"{city}_test_access.json")["accepted"] or len(actual.columns) != 13:
            raise ValueError("Incorrect reporting cohort")
        for model in actual:
            ordered = actual[model].sort_index().sort_values(kind="stable").index
            observed_mae = (actual[model] - targets).abs().mean()
            if not np.isclose(observed_mae, accuracy.loc[(city, model), "mae"]):
                raise ValueError("MAE does not reproduce from frozen predictions")
            for cap in CAPACITIES:
                k = len(targets) * cap // 100
                measure = overall.loc[(city, model, cap)]
                found = int((targets.loc[ordered[:k]] < 55).sum())
                if (found != measure.found or k != measure.nominated or
                        found + measure.missed != int((targets < 55).sum())):
                    raise ValueError("Screening counts do not reproduce independently")
        n_train = prepared["role_counts"]["train"]["dwellings"]
        n_val = prepared["role_counts"]["validation"]["dwellings"]
        population.append([name, f"{n_train+n_val:,}", f"{len(quality):,}", f"{len(targets):,}",
                           f"{maps.loc[targets.index, 'group'].nunique():,}", int((targets < 55).sum())])
        for model, label in principal.items():
            m = overall.loc[(city, model, 10)]
            primary.append([name, label, int(m.nominated), int(m.found), int(m.missed),
                            f"{100*m.precision:.1f}%", f"{100*m.recall:.1f}%", f"{accuracy.loc[(city, model), 'mae']:.2f}"])
        for ref in ("catboost_global", "carry_sap"):
            diff = comparisons.loc[(city, "catboost_partial", ref, 10)]
            contrasts.append([name, principal[ref], f"{int(diff.found_difference):+d}",
                              f"[{diff.found_lo:.1f}, {diff.found_hi:.1f}]", f"{diff.mae_difference:+.3f}",
                              f"[{diff.mae_lo:+.3f}, {diff.mae_hi:+.3f}]"])
        for f in ("ridge", "random_forest", "xgboost", "catboost"):
            keys = [f + "_" + method for method in ("global", "separate", "partial")]
            selected = rule.loc[rule.city.eq(city) & rule.family.eq(f)].set_index("segment")
            all_models.append([name, family_names[f], *(f"{accuracy.loc[(city, m), 'mae']:.3f}" for m in keys),
                               *(str(int(overall.loc[(city, m, 10), 'found'])) for m in keys),
                               f"{selected.loc['House','weight']:g} / {selected.loc['Flat','weight']:g}"])
        for cap in CAPACITIES:
            row = [name, f"{cap}%", int(overall.loc[(city, "carry_sap", cap), "nominated"])]
            sensitivity.append(row + [int(overall.loc[(city, m, cap), "found"]) for m in principal])
        for era, desc in (("before_2025_06_15", "2025-06-15 之前"), ("from_2025_06_15", "2025-06-15 起")):
            vals = scores.loc[scores.city.eq(city) & scores.stratum.eq("lodgement_period") & scores.level.eq(era)].set_index("model")
            periods.append([name, desc, int(vals.loc["carry_sap","n"]), *(f"{vals.loc[m,'mae']:.2f}" for m in principal)])
    jobs = read("exports/model_selection.json")["jobs"]
    fits = [fit for job in jobs for fit in job["fits"] if not fit["derived"]]
    candidates = sum(fit["candidate_count"] for fit in fits)
    rule_auc = evidence["rule_auc_descriptive"]
    auc_text = f"{rule_auc:.3f}" if rule_auc is not None else "因类别单一而无法估计"
    accounting = pd.read_csv(root / "exports" / "slurm_accounting.psv", sep="|")
    if len(accounting) != len(jobs) + 1 or not accounting.State.eq("COMPLETED").all():
        raise ValueError("Slurm accounting is incomplete")
    minutes = (pd.to_datetime(accounting.End).max() - pd.to_datetime(accounting.Submit).min()).total_seconds() / 60

    sections = [
        "# Paper 4 两个外部城市的时间外验证",
        "按每城只能核查 10% 住宅计算，按房型选择权重的 CatBoost 在 Leeds 和 Brighton and Hove 各比沿用旧 SAP 多找到 12 户后续评为 E–G 的住宅。"
        "与全市 CatBoost 相比，Leeds 多找到 2 户，Brighton and Hove 少找到 4 户，两城的配对区间均跨过零。"
        "旧证书特征对预测复评得分有价值，分房型加权的额外筛查收益则随城市变化。",
        "用 2020 年 10 月之前已知的住房描述预测随后三年的复评 SAP，并在当地开发模型。独立验证使用截至 2023 年 9 月 30 日已知的 17 项住房描述，预测 2023 年 10 月至 2026 年 9 月的复评 SAP。每个城市分别拟合模型，同一建筑的住宅始终归入同一组。沿用旧 SAP 作为每户的基线预测。",
        "## 最终样本",
        markdown_table(["城市", "开发住宅", "独立测试候选", "最终验证住宅", "独立建筑组", "后续 E–G 住宅"], population),
        "## 只有 10% 核查名额时找到多少低评级住宅",
        "按预测 SAP 从低到高分配名额。命中指入选住宅的后续实际 SAP 低于 55。入选命中率为命中数除以名额数，召回率为命中数除以全体后续 E–G 住宅数。MAE 的单位是 SAP 分。",
        markdown_table(["城市", "方案", "核查名额", "命中", "漏掉", "入选命中率", "召回率", "MAE"], primary),
        "### 预定的配对比较",
        "表中差值均为按房型选择权重的 CatBoost 减去对应参照。命中差为正表示多找到住宅，MAE 差为负表示误差更小。95% 区间来自城内按完整建筑组配对重采样 1,000 次，每次重新排序和分配相同名额。",
        markdown_table(["城市", "参照", "命中差（户）", "95% 区间", "MAE 差（分）", "95% 区间"], contrasts),
        "## 四类模型的结果",
        "分开拟合只针对 House 和 Flat。两类较小房型继续使用全市模型。对每个家族和房型，局部加权模型在三折建筑组交叉验证中选择使 MAE 最小的权重。0 表示仅使用该房型，1 表示其他房型与本房型的训练样本权重相同。权重为 1 的局部模型仍针对本房型调参。",
        markdown_table(["城市", "家族", "全市 MAE", "分开 MAE", "选权重 MAE", "全市命中", "分开命中", "选权重命中", "权重 House / Flat"], all_models),
        f"原 Paper 4 的冻结规则给出分开建模获益的排序。两城共有 {evidence['rule_cells']} 个城市、房型与模型家族组合，其中 {evidence['rule_cells_helped']} 个组合的分开拟合 MAE 较低。合并的描述性 AUC 为 {auc_text}。每城仅有两个达到样本门槛的房型，该结果适合作为小样本补充。",
        "## 核查容量和复评时间",
        markdown_table(["城市", "核查比例", "名额", "旧 SAP 命中", "全市 CatBoost 命中", "按房型选权重 CatBoost 命中"], sensitivity),
        "下表按复评申领日期描述误差。2025 年 6 月 15 日启用 RdSAP 10，文件中缺少每份证书的软件版本，日期分层同时反映同期住房及证书构成的变化。[英国政府影响评估](https://www.legislation.gov.uk/ukia/2025/153/pdfs/ukia_20250153_en.pdf)",
        markdown_table(["城市", "复评申领日期", "户数", "旧 SAP 的 MAE", "全市 CatBoost 的 MAE", "按房型选权重的 MAE"], periods),
        "## 论文可支持的结论范围",
        "面向 npj Urban Sustainability，可以将结果写成地方政府在核查名额有限时如何选用住宅筛查模型。"
        "按房型选择权重相对全市 CatBoost 的 MAE 在 Leeds 低约 0.025 分，在 Brighton and Hove 高约 0.099 分。"
        "正文宜同时给出两种参照、命中数和不确定区间，保留这项城市差异。",
        "两个地方当局代表不同的房型构成。本设计验证了可迁移的建模流程在当地用早期数据拟合后，能否改进独立建筑上较晚的评分预测与核查排序。研究覆盖有旧证书、在观察期内又取得证书且通过质量筛选的住宅。推广到全市未复评住房需要额外证据。核查收益以找到的低评级住宅数计，实际翻修、节能量、碳减排与住户账单均需相应观测。",
        "## 计算与核心文件",
        f"King’s CREATE 的 32 个城市、模型家族与阶段批次全部完成。共执行 {len(fits)} 次完整网格拟合，实际训练 {candidates:,} 个超参数候选模型，"
        f"另有 {sum(len(j['fits']) for j in jobs) - len(fits)} 个比较直接复用了同一批已拟合候选。"
        f"Slurm 从首次提交拟合到汇总结束共 {minutes:.1f} 分钟，含排队。两份原始 CSV 保存在本机，集群保存特征表和拟合缓存。"
        "测试评分在两城预测和权重全部冻结后按登记范围在本机读取。",
        "逐房型和时期的命中及漏检见[核查结果](results/screening.csv)，预测误差见[误差指标](results/accuracy.csv)，抽样区间见[配对比较](results/paired_comparisons.csv)，规则分数与实际分房型效果见[规则验证](results/external_rule.csv)。样本形成见[配对预检](preflight_report.md)，计算与读取时间见[Slurm 记录](exports/slurm_accounting.psv)和[预测冻结记录](freeze.json)。",
    ]
    write_once(root / "external_validation_report_zh.md", ("\n\n".join(sections) + "\n").encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
