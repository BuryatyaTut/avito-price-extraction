"""Logistic ranker on grouped OOF top proposals. No historical votes or validation labels."""

import json

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.evaluation.common import N, export, indexed, metrics, show, write
from src.paths import WORK, require_hosted


def gather():
    models = {n: indexed(f"retrieval/{n}.csv") for n in ("hybrid", "dialogue", "lexical")}
    folds = [indexed(f"models/tiny808_{f}/pred.csv") for f in range(4)]
    models["tiny"] = indexed("models/tiny808_-1/pred.csv")
    s = indexed("services/raw_scores.csv")
    groups = indexed("evaluation/groups.csv")
    for line in open(WORK / "models/dialogues.jsonl"):
        part, i, f, cat, gold, text, opts = json.loads(line)
        key = ("train" if part in ("fit", "audit") else part, i)
        if part == "fit":
            assert sum(key in z for z in folds) == 1 and key in folds[f]
            models["tiny"][key] = folds[f][key]
        votes = {n: (m[key]["best"], float(m[key]["score"])) for n, m in models.items()}
        if cat == "Services":
            votes.update(
                {n: (s[key][n], float(s[key][n + "_score"])) for n in ["hard", "hierarchy"]}
            )
        yield dict(groups[key], vertical=cat, target=gold), votes


def features(cat, votes, annotation=None):
    raw = list(dict.fromkeys(p for p, q in votes.values() if p != N))
    if annotation and annotation[0] != N and annotation[0] not in raw:
        raw.append(annotation[0])
    for p in raw:
        x = {
            "category": cat,
            "choices": len(raw),
            "units": any(c.isalpha() for c in p),
            "digits": sum(c.isdigit() for c in p),
            "period": p.endswith("."),
        }
        for n, (z, q) in votes.items():
            same = z == p
            x[n + "_win"] = same
            x[n + "_p"] = q * same
            x[n + "_other"] = q * (not same)
            x[n + "_logit"] = np.log((q + 0.01) / (1.01 - q)) * same
        if annotation:
            z, c = annotation
            x.update(
                vote=z == p,
                none=z == N,
                match=(z == p) * c,
                abstain=(z == N) * c,
                rival=(z != p and z != N) * c,
            )
        yield p, x


def fit(items, ann=None):
    data = []
    for r, v in items:
        if r["part"] != "fit":
            continue
        key = (r["source"], int(r["row"]))
        if ann is not None and key not in ann:
            continue
        data.extend(
            (x, p == r["target"])
            for p, x in features(r["vertical"], v, ann.get(key) if ann else None)
        )
    X, y = zip(*data)
    return make_pipeline(
        DictVectorizer(),
        LogisticRegression(C=0.25, solver="liblinear", max_iter=500, random_state=8),
    ).fit(X, y)


def infer(net, cat, v, a=None):
    pp = list(features(cat, v, a))
    if not pp:
        return N, 0.0
    p, x = zip(*pp)
    q = net.predict_proba(x)[:, 1]
    return p[q.argmax()], float(q.max())


def save(net, path):
    d, m = net.steps[0][1], net.steps[1][1]
    (WORK / "models" / path).write_text(
        json.dumps(
            dict(
                intercept=m.intercept_[0],
                coefficients=dict(zip(d.get_feature_names_out(), m.coef_[0])),
            ),
            indent=2,
        )
    )


def main():
    items = list(gather())
    model = fit(items)
    save(model, "ranker.json")
    output = []
    for r, v in items:
        if r["part"] == "fit":
            continue
        best, q = infer(model, r["vertical"], v)
        pred = best if q >= (0.34 if r["vertical"] == "Services" else 0.45) else N
        output.append(dict(r, best=best, score=q, pred=pred))
    write("predictions/stack.csv", output)
    show("stack", metrics([r for r in output if r["part"] == "val"], "pred"))
    export(output, "pred", "predictions/automatic.csv")


if __name__ == "__main__":
    require_hosted()
    main()
