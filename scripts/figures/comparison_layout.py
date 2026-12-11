"""Drawing helpers shared by the original figure panels."""
from __future__ import annotations

WIDTH, HEIGHT = 160.0, 113.0

INK, SOFT, RULE = "#20323c", "#53656e", "#bdcbd0"

TEAL, STEEL, RUST = "#255d6e", "#526f7b", "#a05034"

SECONDARY = "#416c80"

FAMILIES = ("catboost", "ridge", "random_forest", "xgboost")

FAMILY_NAMES = {"catboost": "CatBoost", "ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost"}

COLUMNS = {"N1": (27.4, 66.6, "Local − earlier rating"),
           "N2": (72.3, 111.5, "Type weights − local"),
           "N3": (117.2, 156.4, "Shared − local")}

def interval(axis, row, y, marker, color, key, *, size=3.65, open_face=False, primary=False):
    value = row.per_100_nominations
    point, _, segments = axis.errorbar(
        value, y, xerr=[[value - row.low], [row.high - value]], ls="none", marker=marker,
        markersize=size, mfc="white" if open_face else color, mec=color, mew=0.85 if open_face else 0.55,
        ecolor=color, elinewidth=1.0 if primary else 0.8, capsize=1.35, zorder=4)
    point.set_gid(key + "-point")
    segments[0].set_gid(key + "-interval")
