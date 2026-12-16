"""Aggregate candidate predictions, score exact matches and verify Stepik CSVs."""

import csv
from pathlib import Path

import numpy as np


def best(ds, probs) -> tuple[np.ndarray, np.ndarray]:
    """Take the first maximum in each source row, including rows with repeated IDs."""
    n = len(ds.ids)
    scores = np.asarray(probs, dtype=float)
    groups = np.asarray(ds.groups, dtype=np.intp)
    if scores.shape != (len(ds.candidates),) or groups.shape != scores.shape:
        raise ValueError("Expected one probability and group per candidate")
    if not np.isfinite(scores).all() or (groups < 0).any() or (groups >= n).any():
        raise ValueError("Invalid candidate probability or row index")
    maxima = np.full(n, -np.inf)
    np.maximum.at(maxima, groups, scores)
    winners = np.flatnonzero(scores == maxima[groups])
    first = np.full(n, len(scores), dtype=np.intp)
    np.minimum.at(first, groups[winners], winners)
    present = first < len(scores)
    result = np.full(n, "NONE", dtype=object)
    result[present] = np.asarray(ds.candidates, dtype=object)[first[present]]
    maxima[~present] = 0.0
    return result, maxima


def scores(ds, predictions) -> dict[str, float]:
    """A wrong span on a positive row contributes both an FP and an FN."""
    pred = np.asarray(predictions, dtype=object)
    gold = np.asarray(ds.targets, dtype=object)
    verticals = np.asarray(ds.verticals, dtype=object)
    if pred.shape != (len(ds.ids),) or pred.shape != gold.shape or pred.shape != verticals.shape:
        raise ValueError("Expected one prediction, target and vertical per row")
    result = {}
    for vertical in sorted(set(ds.verticals)):
        mask = verticals == vertical
        count = np.count_nonzero(mask & (pred != "NONE")) + np.count_nonzero(
            mask & (gold != "NONE")
        )
        hits = np.count_nonzero(mask & (gold != "NONE") & (pred == gold))
        result[vertical] = 2 * hits / count if count else 0.0
    result["macro"] = sum(result.values()) / len(result) if result else 0.0
    return result


def write_answer(ds, predictions, path):
    """Preserve the test IDs verbatim and verify a full CSV round trip."""
    path = Path(path)
    predictions = list(predictions)
    if len(ds.ids) != 3349 or len(predictions) != len(ds.ids):
        raise ValueError("Expected 3349 test IDs and 3349 predictions")
    if any(not isinstance(x, str) or not x.strip() for x in [*ds.ids, *predictions]):
        raise ValueError("IDs and predictions must be nonempty strings")
    if len(set(ds.ids)) != len(ds.ids):
        raise ValueError("Duplicate test IDs")
    rows = [["chat_id", "target_price"], *map(list, zip(ds.ids, predictions))]
    with path.open("w", encoding="utf-8", newline="") as out:
        csv.writer(out).writerows(rows)
    with path.open(encoding="utf-8", newline="") as src:
        if list(csv.reader(src, strict=True)) != rows:
            raise ValueError("Output CSV failed verification")
