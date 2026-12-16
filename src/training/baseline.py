"""Optional five-fold baseline for hosted runs only."""

import os

os.environ["OMP_NUM_THREADS"] = "4"

import argparse
import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluation import scores as evaluate
from src.models import alternative as alt_model
from src.models import sparse as sparse_model
from src.paths import require_hosted
from src.preprocessing import pipeline

FOLDS = 5
SEED = 17


def combine(a, b):
    if a.names != b.names:
        raise ValueError("Incompatible feature columns")
    return pipeline.Dataset(
        X=np.vstack((a.X, b.X)),
        names=a.names,
        groups=np.concatenate((a.groups, b.groups + len(a.ids))),
        y=np.concatenate((a.y, b.y)),
        texts=a.texts + b.texts,
        candidates=a.candidates + b.candidates,
        ids=a.ids + b.ids,
        verticals=a.verticals + b.verticals,
        targets=a.targets + b.targets,
    )


def dense_predict(X, y, X_test):
    model = HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.08,
        l2_regularization=1,
        min_samples_leaf=15,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(X, y)
    return model.predict_proba(X_test)[:, 1]


def fingerprint(final):
    """Invalidate predictions when training data, destination or code changes."""
    digest = hashlib.sha256()
    splits = ("train", "val", "test") if final else ("train", "val")
    paths = [pipeline.ROOT / "data" / f"{name}.csv" for name in splits]
    paths.append(Path(__file__))
    for module in (
        pipeline,
        pipeline.context_features,
        pipeline.spans,
        pipeline.advanced,
        sparse_model,
        alt_model,
        evaluate,
    ):
        paths.append(Path(module.__file__))
    for path in paths:
        with path.open("rb") as src:
            digest.update(hashlib.file_digest(src, "sha256").digest())
    return digest.hexdigest()


def checkpoint(path, results):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, **results)
    Path(tmp.name).replace(path)


def train(ds, dest, path, signature):
    if ds.names != dest.names:
        raise ValueError("Incompatible feature columns")
    start = perf_counter()
    # Split conversations first, including conversations with no extracted spans.
    strata = [f"{v}/{t != 'NONE'}" for v, t in zip(ds.verticals, ds.targets)]
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    row_fold = np.empty(len(ds.ids), dtype=np.int8)
    for k, (_, rows) in enumerate(cv.split(ds.ids, strata, groups=ds.ids)):
        row_fold[rows] = k
    folds = row_fold[ds.groups]
    results = dict(row_fold=row_fold, fingerprint=signature, complete=False)
    models = {"sparse": sparse_model, "alt": alt_model}
    for key in models:
        results["oof_" + key] = np.full(len(ds.candidates), np.nan)
        results[key] = np.zeros(len(dest.candidates))

    for k in range(FOLDS):
        fit, hold = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        train_texts = [ds.texts[j] for j in fit]
        predict_texts = [ds.texts[j] for j in hold] + dest.texts
        for key, model in models.items():
            p = model.fit_predict(train_texts, ds.y[fit], predict_texts)
            results["oof_" + key][hold] = p[: len(hold)]
            results[key] += (p[len(hold) :] - results[key]) / (k + 1)
        results["n_folds_done"] = k + 1
        checkpoint(path, results)
        print(f"Fold {k + 1}/{FOLDS} saved at {perf_counter() - start:.1f}s", flush=True)

    # Every training score used here came from a model that excluded this chat.
    oof = 0.7 * results["oof_sparse"] + 0.3 * results["oof_alt"]
    lexical = 0.7 * results["sparse"] + 0.3 * results["alt"]
    results["stacked"] = dense_predict(
        np.column_stack((ds.X, oof)), ds.y, np.column_stack((dest.X, lexical))
    )
    results["complete"] = True
    checkpoint(path, results)
    print(f"Stack saved at {perf_counter() - start:.1f}s", flush=True)
    return results


def cached(path, signature):
    with np.load(path, allow_pickle=False) as arrays:
        if not arrays["complete"] or arrays["n_folds_done"] != FOLDS:
            raise ValueError("Incomplete training run")
        if arrays["fingerprint"] != signature:
            raise ValueError("Source code or data changed. Retrain before prediction.")
        return {key: arrays[key] for key in ("sparse", "alt", "stacked")}


def predict(ds, probabilities, cutoff):
    names, scores = evaluate.best(ds, probabilities)
    return np.where(scores >= cutoff, names, "NONE")


def report(ds, key, predictions):
    scores = evaluate.scores(ds, predictions)
    gold = np.asarray(ds.targets, dtype=object)
    verticals = np.asarray(ds.verticals)
    print(f"{key}  macro F1={scores['macro']:.6f}")
    for vertical in sorted(set(ds.verticals)):
        rows = verticals == vertical
        predicted = rows & (predictions != "NONE")
        tp = np.count_nonzero(predicted & (predictions == gold))
        p = np.count_nonzero(predicted)
        t = np.count_nonzero(rows & (gold != "NONE"))
        print(f"  {vertical:<12} F1={scores[vertical]:.6f}  TP/P/T={tp}/{p}/{t}")


def main():
    require_hosted()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Train on train+val, predict test")
    parser.add_argument("--predict-only", action="store_true", help="Reuse saved scores")
    parser.add_argument("--threshold", type=float, default=0.4, help="Global stacked threshold")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="VERTICAL=VALUE",
        help="Override the stacked threshold for one vertical. Repeatable.",
    )
    args = parser.parse_args()
    split = "test" if args.final else "val"
    signature = fingerprint(args.final)
    dest = pipeline.load(split)
    thresholds = dict.fromkeys(dest.verticals, args.threshold)
    for entry in args.override:
        name, sep, value = entry.partition("=")
        if name not in thresholds or not sep:
            parser.error(f"Expected VERTICAL=VALUE for one of {sorted(thresholds)}")
        try:
            thresholds[name] = float(value)
        except ValueError:
            parser.error("Expected a numeric threshold")
    if any(not 0 <= t <= 1 for t in thresholds.values()):
        parser.error("Thresholds must be between 0 and 1")

    path = pipeline.ROOT / ".cache" / f"{split}.npz"
    if args.predict_only:
        try:
            results = cached(path, signature)
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"Cannot reuse predictions: {error}")
    else:
        ds = pipeline.load("train")
        if args.final:
            ds = combine(ds, pipeline.load("val"))
        results = train(ds, dest, path, signature)

    cuts = np.array([thresholds[v] for v in dest.verticals])
    predictions = predict(dest, results["stacked"], cuts)
    if args.final:
        evaluate.write_answer(dest, predictions, pipeline.ROOT / "answer.csv")
        print("Wrote answer.csv")
    else:
        for key in ("sparse", "alt"):
            report(dest, key, predict(dest, results[key], 0.35))
        report(dest, "stacked", predictions)


if __name__ == "__main__":
    main()
