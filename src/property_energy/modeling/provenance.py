from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import platform
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping

from property_energy.modeling.protocol import FOUNDATION_VERSION


REQUIRED_PROVENANCE_KEYS = (
    "schema_version",
    "input_hashes",
    "configuration_sha256",
    "seed",
    "git_commit",
    "git_dirty",
    "environment_versions",
    "created_at_utc",
    "parent_artifact_hashes",
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DISTRIBUTIONS = (
    "pandas",
    "numpy",
    "openpyxl",
    "scikit-learn",
    "scipy",
    "joblib",
    "lightgbm",
    "xgboost",
    "catboost",
    "torch",
    "transformers",
    "shap",
)


def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _validated_hashes(
    name: str,
    values: Mapping[str, str],
) -> dict[str, str]:
    result = dict(sorted(values.items()))
    for key, value in result.items():
        if (
            not isinstance(key, str)
            or not isinstance(value, str)
            or not _SHA256.fullmatch(value)
        ):
            raise ValueError(f"{name} contains an invalid SHA-256 for {key!r}")
    return result


def _git_metadata() -> tuple[str, bool]:
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Git metadata is required for artifact provenance"
        ) from error
    if not _GIT_COMMIT.fullmatch(commit):
        raise RuntimeError("Git metadata returned an invalid commit SHA")
    return commit, dirty


def git_metadata() -> tuple[str, bool]:
    """Return the validated repository commit and dirty-worktree flag."""
    return _git_metadata()


def _environment_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    try:
        versions.update(
            {distribution: version(distribution) for distribution in _DISTRIBUTIONS}
        )
    except Exception as error:
        raise RuntimeError("Required dependency metadata is unavailable") from error
    return dict(sorted(versions.items()))


def artifact_provenance(
    *,
    input_hashes: Mapping[str, str],
    configuration: Mapping[str, Any],
    seed: int,
    parent_artifact_hashes: Mapping[str, str],
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    environment_versions: Mapping[str, str] | None = None,
    created_at_utc: str | None = None,
    schema_version: str = FOUNDATION_VERSION,
) -> dict[str, Any]:
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not isinstance(schema_version, str) or not schema_version.strip():
        raise ValueError("schema_version must be a non-empty string")
    resolved_commit, resolved_dirty = (
        _git_metadata()
        if git_commit is None or git_dirty is None
        else (git_commit, git_dirty)
    )
    if not isinstance(resolved_commit, str) or not _GIT_COMMIT.fullmatch(
        resolved_commit
    ):
        raise ValueError("git_commit must be a 40-character lowercase SHA")
    if not isinstance(resolved_dirty, bool):
        raise ValueError("git_dirty must be boolean")
    resolved_environment = dict(
        sorted((environment_versions or _environment_versions()).items())
    )
    if not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in resolved_environment.items()
    ):
        raise ValueError("environment_versions must be a string mapping")
    timestamp = created_at_utc or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        raise ValueError("created_at_utc must be an RFC 3339 UTC timestamp")
    return {
        "schema_version": schema_version,
        "input_hashes": _validated_hashes("input_hashes", input_hashes),
        "configuration_sha256": canonical_json_sha256(configuration),
        "seed": seed,
        "git_commit": resolved_commit,
        "git_dirty": resolved_dirty,
        "environment_versions": resolved_environment,
        "created_at_utc": timestamp,
        "parent_artifact_hashes": _validated_hashes(
            "parent_artifact_hashes", parent_artifact_hashes
        ),
    }
