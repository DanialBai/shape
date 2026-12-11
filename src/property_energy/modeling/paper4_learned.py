"""Paper 4 segment pooling study: exploratory analysis X2, learned and clustered segments.

Registration §5 and §11. Both schemes are fitted per development fold on the fold's
fitting rows; other rows are assigned without refitting.

- K: k-means (k = 8, 10 initialisations, seed 42) of the 32-component truncated SVD
  (seed 42) of the Ridge preprocessor output. Other rows join the nearest centre.
  The scheme is label-free.
- L: the leaves of a regression tree (at most 8 leaves, at least 2,000 fitting rows
  per leaf, seed 42) fitted to the target. Inputs are the ordinal-encoded categorical
  fields and median-imputed numerical fields. Other rows follow the tree. L is the
  only outcome-defined segmentation; it is exploratory and never feeds the rule.

The labels are computed once on the coordinator and stored with their hashes. Every
worker then fits the same segments, whatever the floating-point behaviour of its
machine. A cluster or leaf is modelled in a fold when it holds at least 1,000 fitting
rows and 150 development rows. Arms: P_0, P_1 and N. G is the registered global
model; Ridge and Random Forest P_1 are re-selections of G.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from property_energy.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES
from property_energy.data_prep.cities import CITY_BY_SLUG
from property_energy.data_prep.reporting import sha256_file
from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_training as training
from property_energy.preprocessing import build_one_hot_preprocessor

SCHEMES: tuple[str, ...] = ("K", "L")
CLUSTERS = 8
SVD_COMPONENTS = 32
KMEANS_INITS = 10
TREE_LEAVES = 8
TREE_MIN_LEAF = 2_000
SEED = 42
LABELS_DIR = Path("develop") / "x2_segments"


def column(scheme: str, target: str, fold: int) -> str:
    """Label column of a scheme: K is shared by both targets, L is per target."""
    return f"K_f{fold}" if scheme == "K" else f"L_{target}_f{fold}"


def cluster_labels(features: pd.DataFrame, fitting: np.ndarray) -> np.ndarray:
    """Scheme K labels (``k0``–``k7``) of every row, fitted on the ``fitting`` rows only."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD

    preprocessor = build_one_hot_preprocessor(scale_numerical=True).fit(features.loc[fitting])
    svd = TruncatedSVD(n_components=SVD_COMPONENTS, random_state=SEED).fit(preprocessor.transform(features.loc[fitting]))
    model = KMeans(n_clusters=CLUSTERS, n_init=KMEANS_INITS, random_state=SEED)
    model.fit(svd.transform(preprocessor.transform(features.loc[fitting])))
    labels = model.predict(svd.transform(preprocessor.transform(features)))
    return np.array([f"k{label}" for label in labels], dtype=object)


def leaf_labels(features: pd.DataFrame, y: np.ndarray, fitting: np.ndarray) -> np.ndarray:
    """Scheme L labels (``l<node>``) of every row: leaves of a tree fitted to the fitting rows' target."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.tree import DecisionTreeRegressor

    categorical = features.loc[:, list(CATEGORICAL_FEATURES)].astype(object).where(
        features.loc[:, list(CATEGORICAL_FEATURES)].notna(), "__missing__").astype(str)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(categorical.loc[fitting])
    imputer = SimpleImputer(strategy="median").fit(features.loc[fitting, list(NUMERICAL_FEATURES)])
    design_matrix = np.hstack([encoder.transform(categorical), imputer.transform(features.loc[:, list(NUMERICAL_FEATURES)])])
    tree = DecisionTreeRegressor(max_leaf_nodes=TREE_LEAVES, min_samples_leaf=TREE_MIN_LEAF, random_state=SEED)
    tree.fit(design_matrix[fitting], np.asarray(y, dtype=float)[fitting])
    return np.array([f"l{leaf}" for leaf in tree.apply(design_matrix)], dtype=object)


def build_labels(root: Path, *, stage: str = "develop", cities: Sequence[str] | None = None) -> Path:
    """Compute and store the K and L labels of every development fold (coordinator only)."""
    from property_energy.modeling import paper4_dispatch as dispatch

    root = Path(root)
    folder = root / LABELS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "registration": "§5 K and L; §11 X2 (exploratory)",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parameters": {"clusters": CLUSTERS, "svd_components": SVD_COMPONENTS, "kmeans_inits": KMEANS_INITS,
                       "tree_leaves": TREE_LEAVES, "tree_min_leaf": TREE_MIN_LEAF, "seed": SEED},
        "files": {},
    }
    for city in cities or [spec.slug for spec in design.ALL_CITIES]:
        rows, features, outcomes, _ = dispatch.city_inputs(root, stage, city)
        x = features.loc[rows["split_row_id"]]
        table = pd.DataFrame({"split_row_id": rows["split_row_id"].astype(str)})
        for fold in range(design.FOLDS):
            fitting = design.fold_roles(rows, fold)["fitting"]
            table[column("K", "", fold)] = cluster_labels(x, fitting)
            for target in design.TARGETS:
                y = outcomes.loc[rows["split_row_id"], target].to_numpy(dtype=float)
                table[column("L", target, fold)] = leaf_labels(x, y, fitting)
        path = folder / f"{city}.csv"
        table.to_csv(path, index=False)
        record["files"][f"{city}.csv"] = sha256_file(path)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def load_labels(root: Path, city: str) -> pd.DataFrame:
    folder = Path(root) / LABELS_DIR
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = folder / f"{city}.csv"
    if sha256_file(path) != record["files"][f"{city}.csv"]:
        raise ValueError(f"{path} does not match its X2 label manifest")
    return pd.read_csv(path, dtype=str).set_index("split_row_id")


def modelled(labels_fit: np.ndarray, labels_dev: np.ndarray) -> tuple[str, ...]:
    """Clusters or leaves with at least 1,000 fitting rows and 150 development rows in the fold."""
    fit_counts = pd.Series(labels_fit).value_counts()
    dev_counts = pd.Series(labels_dev).value_counts()
    return tuple(sorted(label for label, count in fit_counts.items()
                        if count >= design.FOLD_MIN_FITTING and dev_counts.get(label, 0) >= design.FOLD_MIN_DEVELOPMENT))


def learned_tasks(
    root: Path,
    *,
    stage: str,
    city: str,
    targets: Sequence[str],
    folds: Sequence[int],
    families: Sequence[str],
) -> Iterator[Any]:
    """X2 tasks of one city: P_0, P_1 (fitted or derived) and N for every modelled K cluster and L leaf."""
    from property_energy.modeling import paper4_dispatch as dispatch

    spec = CITY_BY_SLUG[city]
    rows, features, outcomes, _ = dispatch.city_inputs(root, stage, city)
    labels = load_labels(root, city)
    for target in targets:
        values = outcomes[target]
        for fold in folds:
            frames = dispatch.fold_frames(rows, features, values, fold)
            for scheme in SCHEMES:
                name = column(scheme, target, fold)
                fit_labels = labels.loc[frames.fit_rows["split_row_id"], name].to_numpy(dtype=object)
                dev_labels = labels.loc[frames.dev_rows["split_row_id"], name].to_numpy(dtype=object)
                eval_labels = labels.loc[frames.eval_rows["split_row_id"], name].to_numpy(dtype=object)
                segments = modelled(fit_labels, dev_labels)
                for family in families:
                    base = {"city": city, "target": target, "fold": fold, "family": family, "scheme": scheme, "variant": ""}
                    global_request = training.FitRequest(
                        family=family, target=target, fitting=frames.fit_x, fitting_y=frames.fit_y,
                        development=frames.dev_x, development_y=frames.dev_y, predict={"evaluation": frames.eval_x},
                    )
                    for segment in segments:
                        in_fit, in_dev, in_eval = fit_labels == segment, dev_labels == segment, eval_labels == segment
                        if not in_eval.any():
                            continue
                        seg_dev_x, seg_dev_y = frames.dev_x.loc[in_dev], frames.dev_y[in_dev]
                        seg_eval = {"evaluation": frames.eval_x.loc[in_eval]}
                        entry = {**base, "segment": segment}
                        yield dispatch.Task(
                            "fit",
                            {**entry, "arm": "P_0", "w": 0.0},
                            training.FitRequest(
                                family=family, target=target, fitting=frames.fit_x.loc[in_fit],
                                fitting_y=frames.fit_y[in_fit], development=seg_dev_x, development_y=seg_dev_y,
                                predict=seg_eval,
                            ),
                        )
                        if family in ("ridge", "random_forest"):
                            yield dispatch.Task(
                                "derived",
                                {**entry, "arm": "P_1", "w": 1.0},
                                global_key=global_request.cache_key(),
                                development_ids=seg_dev_x.index,
                                development_y=seg_dev_y,
                                evaluation_ids=seg_eval["evaluation"].index,
                            )
                        else:
                            yield dispatch.Task(
                                "fit",
                                {**entry, "arm": "P_1", "w": 1.0},
                                training.FitRequest(
                                    family=family, target=target, fitting=frames.fit_x, fitting_y=frames.fit_y,
                                    development=seg_dev_x, development_y=seg_dev_y, predict=seg_eval,
                                ),
                            )
                        chosen = design.closest_greedy_groups(
                            frames.fit_rows, city_code=spec.code, purpose=design.size_purpose(scheme, segment, fold),
                            target_rows=int(in_fit.sum()),
                        )
                        in_subset = frames.fit_rows["building_group_key"].astype(str).isin(chosen).to_numpy()
                        yield dispatch.Task(
                            "fit",
                            {**entry, "arm": "N", "w": ""},
                            training.FitRequest(
                                family=family, target=target, fitting=frames.fit_x.loc[in_subset],
                                fitting_y=frames.fit_y[in_subset], development=seg_dev_x, development_y=seg_dev_y,
                                predict=seg_eval,
                            ),
                        )
