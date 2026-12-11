"""Review places that go to different homes under two strategies of the national test.

Computed after the unsealing (specification of 2026-12-10), descriptively and without a criterion. The
module forms each strategy's list as the frozen evaluation does and counts the places that two lists
fill with different homes. It reads the frozen forecasts and the `eligible` column of the stored cache.
It does not read the later ratings, decrypts nothing and opens no model.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from property_energy.external_validation.evaluation import selections
from property_energy.external_validation.prepare import digest
from property_energy.national_validation.evaluation import CAPACITIES, CARRY, PRIMARY, SEED, read_json

FAMILY = PRIMARY["family"]
ARMS = {"earlier": CARRY, "local": f"{FAMILY}_global", "weights": f"{FAMILY}_partial",
        "separate": f"{FAMILY}_separate", "shared": f"{FAMILY}_shared"}
# (first strategy, second strategy, registered analysis set), fixed by the specification.
COMPARISONS = (("shared", "local", "N1"), ("shared", "local", "N3"), ("weights", "local", "N2"),
               ("separate", "local", "N2"), ("local", "earlier", "N1"), ("shared", "earlier", "N1"))
PAIRS = tuple(dict.fromkeys((a, b) for a, b, _ in COMPARISONS))
KEYS = ["authority", "row_id"]


def load_rows(root: Path) -> pd.DataFrame:
    """Eligible test homes with their frozen forecasts; the later ratings stay unread."""
    frozen = read_json(root / "freeze.json")
    receipt = read_json(root / "test_access.json")
    cache = root / "private" / "test_quality.parquet"
    if digest(cache) != receipt["cache_sha256"] or receipt["freeze_sha256"] != digest(root / "freeze.json") or \
            any(digest(root / "exports" / name) != checksum for name, checksum in frozen["exports"].items()):
        raise ValueError("Forecasts or the stored cache differ from the freeze")
    eligible = pd.read_parquet(cache, columns=[*KEYS, "eligible"])
    rows = pd.read_parquet(root / "exports" / "test_map.parquet", columns=[*KEYS, "group", CARRY])
    rows = rows.merge(eligible, on=KEYS, validate="one_to_one")
    forecasts = pd.read_parquet(root / "exports" / "forecasts.parquet",
                                columns=[*KEYS, *(name for name in ARMS.values() if name != CARRY)])
    return rows.loc[rows["eligible"]].merge(forecasts, on=KEYS, validate="one_to_one")


def ranks(part: pd.DataFrame) -> dict[str, np.ndarray]:
    """Registered order of an authority's test homes for each strategy: ascending forecast, then row order."""
    ids = part.index.to_numpy()
    return {arm: np.lexsort((ids, part[column].to_numpy(dtype=float))) for arm, column in ARMS.items()}


def lists(part: pd.DataFrame) -> dict[str, np.ndarray]:
    """Membership of each strategy's list at every capacity (capacities by homes)."""
    unit = np.ones(len(part), dtype=int)
    chosen = {}
    for arm, rank in ranks(part).items():
        member = np.zeros((len(CAPACITIES), len(part)), dtype=bool)
        for c, capacity in enumerate(CAPACITIES):
            member[c, rank[selections(rank, unit, capacity).astype(bool)]] = True
        chosen[arm] = member
    return chosen


def replicates(authority: str, part: pd.DataFrame, draws: int) -> Iterator[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Registered resamples of whole building groups: multiplicities and each strategy's selected appearances."""
    order = ranks(part)
    _, group_number = np.unique(part["group"].to_numpy(), return_inverse=True)
    groups = int(group_number.max()) + 1
    rng = np.random.default_rng([SEED, zlib.crc32(authority.encode())])
    for _ in range(draws):
        multiplicity = np.bincount(rng.integers(groups, size=groups), minlength=groups)[group_number]
        selected = {}
        for arm, rank in order.items():
            taken = np.zeros((len(CAPACITIES), len(part)), dtype=np.int64)
            for c, capacity in enumerate(CAPACITIES):
                taken[c, rank] = selections(rank, multiplicity, capacity)
            selected[arm] = taken
        yield multiplicity, selected


def evaluate_authority(authority: str, part: pd.DataFrame, *, draws: int) -> dict:
    """Places and changed places of one authority, as point counts and over the registered resamples."""
    if not part.index.is_monotonic_increasing or not part.index.is_unique:
        raise ValueError("Test rows must be sorted by row order")
    if not np.isfinite(part[list(ARMS.values())].to_numpy(dtype=float)).all():
        raise ValueError(f"{authority}: a forecast is missing")
    chosen = lists(part)
    nominations = np.array([len(part) * capacity // 100 for capacity in CAPACITIES])
    for arm, member in chosen.items():
        if (member.sum(axis=1) != nominations).any():
            raise ValueError(f"{authority}: the list of {arm} has another length")
    changed = {pair: (chosen[pair[0]] & ~chosen[pair[1]]).sum(axis=1) for pair in PAIRS}
    nominated = np.zeros((draws, len(CAPACITIES)), dtype=np.int64)
    changed_draws = {pair: np.zeros((draws, len(CAPACITIES)), dtype=np.int64) for pair in PAIRS}
    for b, (multiplicity, selected) in enumerate(replicates(authority, part, draws)):
        nominated[b] = [int(multiplicity.sum()) * capacity // 100 for capacity in CAPACITIES]
        for a, other in PAIRS:
            changed_draws[(a, other)][b] = nominated[b] - np.minimum(selected[a], selected[other]).sum(axis=1)
    return {"authority": authority, "n": len(part), "nominations": nominations,
            "listed": {arm: member.sum(axis=1) for arm, member in chosen.items()}, "changed": changed,
            "nominated_draws": nominated, "changed_draws": changed_draws}


def evaluate_members(rows: pd.DataFrame, members: Sequence[str], draws: int) -> dict[str, dict]:
    wanted = set(members)
    results = {}
    for authority, part in rows.loc[rows["authority"].isin(wanted)].groupby("authority", sort=True):
        results[authority] = evaluate_authority(authority, part.set_index("row_id").sort_index(), draws=draws)
    if set(results) != wanted:
        raise ValueError("An authority of the analysis sets has no test home")
    return results


def turnover_table(results: Mapping[str, dict], sets: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """One line per comparison, analysis set and capacity."""
    lines = []
    for a, b, name in COMPARISONS:
        use = [results[authority] for authority in sets[name]]
        for c, capacity in enumerate(CAPACITIES):
            places = sum(int(r["nominations"][c]) for r in use)
            changed = sum(int(r["changed"][(a, b)][c]) for r in use)
            draws = 100 * sum(r["changed_draws"][(a, b)][:, c] for r in use) / sum(r["nominated_draws"][:, c] for r in use)
            low, high = np.quantile(draws, [0.025, 0.975])
            lines.append({"first": a, "second": b, "set": name, "capacity_percent": capacity,
                          "authorities": len(use), "dwellings": sum(r["n"] for r in use), "places": places,
                          "changed_places": changed, "shared_places": places - changed,
                          "changed_percent": 100 * changed / places, "changed_percent_lo": float(low),
                          "changed_percent_hi": float(high)})
    return pd.DataFrame(lines)


def authority_table(results: Mapping[str, dict], labels: Mapping[str, str]) -> pd.DataFrame:
    """Changed places of every authority at the registered primary capacity."""
    c = CAPACITIES.index(PRIMARY["capacity"])
    lines = []
    for authority, result in sorted(results.items()):
        line = {"authority": authority, "label": labels[authority], "dwellings": result["n"],
                "places": int(result["nominations"][c])}
        line.update({f"{a}_vs_{b}_changed": int(result["changed"][(a, b)][c]) for a, b in PAIRS})
        lines.append(line)
    return pd.DataFrame(lines)


def reproduce(results: Mapping[str, dict], root: Path) -> list[dict]:
    """Stop unless every authority's stored test homes and nominations are reproduced."""
    stored = pd.read_csv(root / "results" / "screening_by_authority.csv")
    stored = stored.loc[stored["sap_below"].eq(PRIMARY["threshold"])].set_index(
        ["authority", "model", "capacity_percent"])[["dwellings", "nominated"]]
    checked = 0
    for authority, result in results.items():
        for arm, column in ARMS.items():
            for c, capacity in enumerate(CAPACITIES):
                line = stored.loc[(authority, column, capacity)]
                if (int(line["dwellings"]), int(line["nominated"])) != (result["n"], int(result["listed"][arm][c])):
                    raise ValueError(f"{authority}: the stored list of {column} at {capacity}% is not reproduced")
                checked += 1
    return [{"authority_lists": checked, "reproduced": True}]


NAMES = {"shared": "Shared model", "local": "local model", "weights": "Type weights", "separate": "Separate by type",
         "earlier": "earlier rating"}
SET_TEX = {"N1": "307", "N2": "158", "N3": "181"}


def _share(line: pd.Series) -> str:
    return f"{line['changed_percent']:.1f} ({line['changed_percent_lo']:.1f}--{line['changed_percent_hi']:.1f})"


def table_tex(table: pd.DataFrame) -> str:
    """Supplementary table fragment of the changed places."""
    rows = []
    primary = PRIMARY["capacity"]
    for a, b, name in COMPARISONS:
        part = table.loc[table["first"].eq(a) & table["second"].eq(b) & table["set"].eq(name)].set_index("capacity_percent")
        if SET_TEX[name] != str(int(part.loc[primary, "authorities"])):
            raise ValueError("Unexpected number of authorities in an analysis set")
        first = NAMES[a][0].upper() + NAMES[a][1:]
        cells = [f"{first} and {NAMES[b]}", SET_TEX[name], f"{int(part.loc[primary, 'places']):,}",
                 f"{int(part.loc[primary, 'changed_places']):,}", *(_share(part.loc[capacity]) for capacity in CAPACITIES)]
        rows.append("    " + " & ".join(cells) + r" \\")
    head = [
        r"\begin{table}[!htbp]",
        r"  \centering",
        r"  \caption{Review places that two strategies fill with different homes, for CatBoost. The two lists of a "
        r"comparison have the same length in every authority. Places and different homes are counts at 10\% capacity. "
        r"The shares give the different homes as a percentage of the places at the three capacities, with 95\% "
        r"intervals from the paired resamples of the national test. The lists were compared from the forecasts alone. "
        r"The table was computed after the later ratings had been read and carries no registered verdict.}",
        r"  \label{tab:si-national-turnover}",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{@{}lrrrlll@{}}",
        r"    \toprule",
        r"    & & & Different & \multicolumn{3}{c}{Share of places by capacity (\%)} \\",
        r"    \cmidrule(l){5-7}",
        r"    Lists compared & Auth. & Places & homes & 5\% & 10\% & 20\% \\",
        r"    \midrule",
    ]
    tail = [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join([*head, *rows, *tail]) + "\n"
