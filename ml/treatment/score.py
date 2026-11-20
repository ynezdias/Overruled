"""
Vindication score: one number (0-1) per dissent, from how later majorities treated it.

Each later majority's treatment gets a weight:
    not_about_this_dissent  ignored
    cited_to_reject         0     (and it pulls the score down, see below)
    cited                   0.05
    favorable               0.35
    relied_on               0.70
    adopted                 1.00
weighted by the classifier's confidence (human labels count as 1).

    score = (1 - prod(1 - w_i * c_i)) * 0.85 ** n_rejections

This is a "noisy-OR": the strongest treatment dominates, more favorable
treatments push the score up without ever passing 1, and plain citations
add almost nothing, so the score is about treatment, not citation counts.
One adoption gives 1.0; two favorable mentions give ~0.58; ten plain cites give ~0.40.

The weights are a team decision; change them here and every report updates.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

WEIGHTS = {"not_about_this_dissent": None, "cited_to_reject": 0.0, "cited": 0.05,
           "favorable": 0.35, "relied_on": 0.70, "adopted": 1.0}
REJECT_PENALTY = 0.85
RANK = ["cited_to_reject", "cited", "favorable", "relied_on", "adopted"]


def vindication_score(treatments: Iterable[tuple[str, float]]) -> float:
    """treatments: (label, confidence) for every later majority that refers to the dissent."""
    keep = 1.0
    n_reject = 0
    for label, conf in treatments:
        w = WEIGHTS.get(label)
        if w is None:
            continue
        if label == "cited_to_reject":
            n_reject += 1
        keep *= 1 - w * max(0.0, min(1.0, conf))
    return round((1 - keep) * REJECT_PENALTY ** n_reject, 4)


def highest(labels: Iterable[str]) -> Optional[str]:
    ranked = [l for l in labels if l in RANK]
    return max(ranked, key=RANK.index) if ranked else None


if __name__ == "__main__":
    for name, t in [("adopted once", [("adopted", 1)]),
                    ("two favorable", [("favorable", 1)] * 2),
                    ("ten plain cites", [("cited", 1)] * 10),
                    ("relied on + rejected", [("relied_on", 1), ("cited_to_reject", 1)]),
                    ("nothing", [])]:
        print(f"{name:>22}: {vindication_score(t):.3f}")
    assert math.isclose(vindication_score([("adopted", 1)]), 1.0)
