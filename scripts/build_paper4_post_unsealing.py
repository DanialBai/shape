"""Paper 4: descriptive analyses requested after the one-time unsealing (within-family AUC of the rule).

Spec: docs/superpowers/specs/2026-11-16-paper4-within-family-auc.md. Reads no new outcome; writes
outputs/paper4_segment_pooling_20261114/post_unsealing/.
"""

from __future__ import annotations

# ruff: noqa: E402 -- repository entry points add the local src tree first.

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for folder in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from property_energy.modeling import paper4_design as design
from property_energy.modeling import paper4_post_unsealing as post
from run_paper4_segment_pooling import disable_power_throttling


def main() -> int:
    print(disable_power_throttling(), file=sys.stderr, flush=True)
    print(post.write_within_family_auc(design.STUDY_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
