"""Paper 4 segment pooling study: descriptive analyses requested after the one-time unsealing.

Each analysis here was requested by the author after the unsealing. Each is fixed in a dated
spec before it is computed, carries no verdict and is reported as computed after the
unsealing.

The module reads:

- the frozen predictions;
- the unsealed outcomes, through the ledgered loader's cache, which adds no ledger event;
- stored study files.

It writes only under ``post_unsealing/``.

The one analysis so far is the within-family discrimination of the segmentation rule
(``docs/superpowers/specs/2026-11-16-paper4-within-family-auc.md``).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_analysis as analysis
from property_energy.modeling import paper4_confirm as confirm
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_develop as develop
from property_energy.modeling import paper4_runner as runner

OUTPUT_DIR = "post_unsealing"
SPEC = "docs/superpowers/specs/2026-11-16-paper4-within-family-auc.md"
TOLERANCE = 1e-12
POOLED = "all primary families"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rule_cells(tables: Mapping[tuple[str, str, str], pd.DataFrame], contexts_: Mapping[str, pd.DataFrame],
               modelled: Mapping[tuple[str, str], Sequence[str]], counts: Mapping[str, np.ndarray],
               rule: Mapping[str, Any], features: pd.DataFrame, *, target: str,
               cities: Sequence[str] = confirm.FIVE_CITY_POOL) -> tuple[pd.DataFrame, np.ndarray]:
    """The cells of H6, built as ``paper4_confirm.h6`` builds them.

    Returns the cells with their rule score and point net, and the replicate nets as a
    replicates × cells matrix.
    """
    records: list[dict[str, Any]] = []
    replicate_nets: list[np.ndarray] = []
    for city in cities:
        context = contexts_[city]
        for family in design.PRIMARY_FAMILIES:
            table = tables.get((city, target, family))
            if table is None:
                continue
            for scheme in develop.RULE_SCHEMES:
                for segment in modelled.get((city, scheme), ()):
                    rows = table.index[context.loc[table.index, scheme].eq(segment).to_numpy()]
                    name = develop.column(scheme, "P_0")
                    if not len(rows) or name not in table:
                        continue
                    p0 = table.loc[rows, name].to_numpy(dtype=float)
                    if np.isnan(p0).any():
                        continue
                    codes = analysis._group_codes(context, rows)
                    y = context.loc[rows, target].to_numpy(dtype=float)
                    g = table.loc[rows, "G"].to_numpy(dtype=float)
                    quantities = {"P_0": {city: (codes, np.abs(p0 - y))}, "G": {city: (codes, np.abs(g - y))}}
                    point = {arm: analysis._pooled_mae(per_city) for arm, per_city in quantities.items()}
                    replicates = analysis.bootstrap_mae(contexts_, counts, quantities)
                    records.append({"city": city, "family": family, "scheme": scheme, "segment": segment,
                                    "dwellings": int(len(rows)), "net": point["P_0"] - point["G"]})
                    replicate_nets.append(replicates["P_0"] - replicates["G"])
    data = pd.DataFrame(records).merge(features.loc[features["target"].eq(target)],
                                       on=["city", "family", "scheme", "segment"], how="left")
    data["score"] = develop.rule_scores(rule, data)
    data["helps"] = (data["net"] < 0).astype(int)
    return data, np.column_stack(replicate_nets)


def auc_summary(helps: np.ndarray, scores: np.ndarray, replicate_helps: np.ndarray) -> dict[str, Any]:
    """Point AUC and 95% percentile interval over the replicates in which both classes occur."""
    helps = np.asarray(helps, dtype=int)
    point = float(roc_auc_score(helps, scores)) if len(set(helps)) == 2 else math.nan
    aucs = np.array([roc_auc_score(row, scores) if len(set(row)) == 2 else np.nan for row in replicate_helps])
    defined = int(np.isfinite(aucs).sum())
    low = float(np.nanpercentile(aucs, 2.5)) if defined else math.nan
    high = float(np.nanpercentile(aucs, 97.5)) if defined else math.nan
    return {"cells": int(len(helps)), "helped": int(helps.sum()), "helped_share": float(helps.mean()), "auc": point,
            "low": low, "high": high, "replicates_defined": defined, "replicates_dropped": int(len(aucs) - defined)}


def within_family_auc(data: pd.DataFrame, replicate_nets: np.ndarray, *, target: str) -> pd.DataFrame:
    """The rule's AUC over all primary-family cells (H6's quantity) and within each family."""
    helps = data["helps"].to_numpy(dtype=int)
    scores = data["score"].to_numpy(dtype=float)
    replicate_helps = (np.asarray(replicate_nets) < 0).astype(int)
    rows = [{"target": target, "family": POOLED, **auc_summary(helps, scores, replicate_helps)}]
    for family in design.PRIMARY_FAMILIES:
        mask = data["family"].eq(family).to_numpy()
        if mask.any():
            rows.append({"target": target, "family": family,
                         **auc_summary(helps[mask], scores[mask], replicate_helps[:, mask])})
    return pd.DataFrame(rows)


def check_pooled(summary: pd.DataFrame, stored: Mapping[str, Any]) -> dict[str, float]:
    """The pooled row must reproduce the stored H6 cells, AUC and 2.5th percentile."""
    pooled = summary.loc[summary["family"].eq(POOLED)].iloc[0]
    differences = {"auc": abs(float(pooled["auc"]) - float(stored["auc"])),
                   "low_2_5": abs(float(pooled["low"]) - float(stored["low_2_5"])),
                   "helps_share": abs(float(pooled["helped_share"]) - float(stored["helps_share"]))}
    if int(pooled["cells"]) != int(stored["cells"]) or max(differences.values()) > TOLERANCE:
        raise ValueError(f"the pooled AUC does not reproduce the stored H6 result: {differences}")
    return differences


def write_within_family_auc(root: Path) -> Path:
    """``post_unsealing/within_family_auc.csv`` with a README and hash manifest; reads no new outcome."""
    root = Path(root)
    confirm.verify_freeze(root)
    hypotheses_path = root / "evaluate" / "hypotheses.json"
    if not (root / "unseal" / "read_record.json").exists() or not hypotheses_path.exists():
        raise FileNotFoundError("the within-family AUC follows the unsealing and the evaluation")
    events_before = len(runner.read_ledger(root)["events"])
    hypotheses = json.loads(hypotheses_path.read_text(encoding="utf-8"))
    tables = confirm.tables_from_long(pd.read_parquet(root / confirm.FREEZE_DIR / "confirmation_predictions.parquet"))
    contexts_ = confirm.confirmation_contexts(root)
    modelled = {(city, scheme): develop.modelled_segments(root, city, scheme) for city in contexts_ for scheme in design.SCHEMES}
    counts = analysis.bootstrap_counts(contexts_)
    features = pd.read_csv(root / confirm.FREEZE_DIR / "confirmation_features.csv", dtype={"segment": str})
    rules = json.loads((root / "rule" / "rule.json").read_text(encoding="utf-8"))
    summaries, checks = [], {}
    for block, target in (("primary", "SAP"), ("secondary_EI", "EI")):
        data, replicate_nets = rule_cells(tables, contexts_, modelled, counts, rules[target], features, target=target)
        summary = within_family_auc(data, replicate_nets, target=target)
        checks[target] = check_pooled(summary, hypotheses[block]["H6"])
        summaries.append(summary)
    events_after = runner.read_ledger(root)["events"]
    if len(events_after) != events_before:
        raise RuntimeError("the analysis added a ledger event; it may only use the cached unsealed outcomes")
    folder = root / OUTPUT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(folder / "within_family_auc.csv", index=False)
    readme = (
        "# Analyses computed after the one-time unsealing\n\n"
        "Each analysis here was requested by the author after the unsealing, fixed in a dated spec before it was\n"
        "computed, and is reported as computed after the unsealing, without a verdict. None changes a registered\n"
        "result.\n\n"
        "## Within-family discrimination of the segmentation rule (2026-11-16)\n\n"
        f"- Spec: `{SPEC}`. Author's request: \"同意，预览通过，按推荐加入组内AUC\".\n"
        "- `within_family_auc.csv`: per target, the AUC of the rule's score against whether separation helped\n"
        "  (net < 0), over all 392 H6 cells and within each primary family. Each value carries a 95% percentile\n"
        "  interval from the registered bootstrap (1,000 replicates, seed 42, the evaluation's resampled groups).\n"
        "  Replicates in which a family's cells are all one class are dropped and counted.\n"
        "- Check before writing: the pooled row reproduces the stored H6 cells, AUC and 2.5th percentile exactly.\n"
    )
    (folder / "README.md").write_text(readme, encoding="utf-8")
    inputs = ["freeze/freeze.json", "freeze/confirmation_predictions.parquet", "freeze/confirmation_features.csv",
              "rule/rule.json", "evaluate/hypotheses.json", "unseal/read_record.json",
              *(f"outcomes/unseal/{city}.pkl" for city in sorted(contexts_))]
    manifest = {
        "created_at_utc": _now(),
        "status": "computed after the one-time unsealing; descriptive; no verdict",
        "spec": SPEC,
        "code_sha256": {"paper4_post_unsealing": sha256_file(Path(__file__).resolve()), **confirm.code_hashes()},
        "inputs": {name: sha256_file(root / name) for name in inputs},
        "ledger": {"events": len(events_after), "head": events_after[-1]["event_sha256"]},
        "checks": {"pooled_reproduces_h6": checks},
        "outputs": {name: sha256_file(folder / name) for name in ("within_family_auc.csv", "README.md")},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return folder / "within_family_auc.csv"
