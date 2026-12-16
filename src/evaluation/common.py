"""Exact positive F1, paired by duplicate component within each category."""

import csv
from collections import defaultdict

from src.paths import WORK

CATS = ("Goods", "Realty", "Services", "Transport")
N = "NONE"


def read(path):
    with open(WORK / path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open(WORK / path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def indexed(path):
    rows = read(path)
    mapping = {(r["source"], int(r["row"])): r for r in rows}
    assert len(mapping) == len(rows)
    return mapping


def metrics(rows, col, base=None, draws=0):
    import numpy as np

    out = []
    rng = np.random.default_rng(814)
    for cat in CATS:
        group = defaultdict(lambda: np.zeros(6, dtype=int))
        fixed = broken = changed = 0
        for r in rows:
            if r["vertical"] != cat:
                continue
            y = r["target"]
            assert y and y != "?"
            p = r[col]
            q = r[base] if base else p
            group[r["group"]] += np.array([p == y != N, p != N, y != N, q == y != N, q != N, 1])
            fixed += int(p == y and p != q)
            broken += int(q == y and p != q)
            changed += int(p != q)
        v = np.array(list(group.values()))
        t, p, g, t0, p0, n = map(int, v.sum(axis=0))
        f = 2 * t / max(1, p + g)
        out.append(
            dict(
                category=cat,
                n=n,
                tp=t,
                predicted=p,
                gold=g,
                precision=t / max(p, 1),
                recall=t / max(g, 1),
                f1=f,
                delta=f - 2 * t0 / max(1, p0 + g),
                changed=changed,
                fixed=fixed,
                broken=broken,
            )
        )
        if draws:
            samples = []
            for j in range(0, draws, 100):
                t, p, g, t0, p0, _ = (
                    v[rng.integers(len(v), size=(min(100, draws - j), len(v)))].sum(1).T
                )
                a = 2 * t / np.maximum(p + g, 1)
                samples.extend(zip(a, a - 2 * t0 / np.maximum(p0 + g, 1)))
            out[-1]["samples"] = np.asarray(samples)
    macro = np.mean([r["f1"] for r in out])
    minimum = min(r["f1"] for r in out)
    if draws:
        mean = np.mean([r["samples"] for r in out], axis=0)
    for row in out:
        row.update(macro=macro, minimum=minimum)
        if draws:
            for prefix, d in (("", row.pop("samples")), ("macro_", mean)):
                (lo, a), (hi, b) = np.percentile(d, [2.5, 97.5], axis=0)
                row.update(
                    {
                        prefix + "lo": lo,
                        prefix + "hi": hi,
                        prefix + "delta_lo": a,
                        prefix + "delta_hi": b,
                    }
                )
    return out


def show(name, rows):
    print(
        name,
        *[round(x["f1"], 6) for x in rows],
        round(rows[0]["macro"], 6),
        sum(x["fixed"] for x in rows),
        sum(x["broken"] for x in rows),
    )


def export(data, col, name):
    out = [
        dict(chat_id=r["chat_id"], target_price=r[col])
        for r in data
        if r.get("part") == "test" or r.get("split") == "test"
    ]
    assert len(out) == 3349 and len(set(r["chat_id"] for r in out)) == 3349
    write(name, out)
