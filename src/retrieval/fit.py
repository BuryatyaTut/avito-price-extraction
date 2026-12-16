"""Nested cross-fitting of retrieval support, lexical probes and a structural ranker."""

import csv
import itertools
import re
import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.features.context import features
from src.paths import require_hosted
from src.retrieval.data import HERE, candidates, clean, dataset

MILLION = re.compile(r"мл|мил|лям|лимон|мульт|[кk]{2}")
THOUSAND = re.compile(r"ты|кос|штук|[ткk](?:\W|р|$)")
CUES = [
    re.compile(r"\b(?:" + p + r")")
    for p in [
        r"рассмотр|устро|интерес|бюдж|предл|готов|возмож|выдел|рассчитыв",
        r"забер|возьм|куплю|беру|купим|приеду|даю|дам|оплачу|договор",
        r"сделае|возьмете|сможе|отда|продад|соглас|уступ|пойде|хватит",
        r"выкуп|сда[мт]|продаю|могу отдать|мой цен|свою",
        r"уже|раньше|было|обошл|платил|отдал|прошл|делали|нашел|нашла|сделал",
        r"ставк|тариф|час|сут|смен|оплата|стоимо|цен|сколько",
        r"скид|скин|сброс|убрать|сниз|подвин|минус",
        r"обмен|доплат|плюс|добав|взнос|залог|комис|предопл",
        r"достав|отправ|курьер|пересыл|выезд|растамож",
        r"дорог|много|нужн|мало|миним|дешев|ниже|оглас|нет|не могу|край",
        r"телеф|напиши|номер|штук|квадрат|метр|мес|день|час|лет|год|адрес|км",
    ]
]


def amount(v):
    raw = re.search(r"\d+(?:(?:\s+|[.,])\d{3}(?!\d))*(?:[.,]\d+)?", v)
    if not raw:
        return 0
    num = re.sub(r"[\s.,](?=\d{3}(?!\d))", "", raw[0]).replace(",", ".")
    scale = 1e6 if MILLION.search(v) else 1e3 if THOUSAND.search(v) else 1
    return min(float(num) * scale, 1e12)


def structural(cat, msg, cs):
    texts = [m["text"] for m in msg]
    cleaned = [clean(t) for t in texts]
    vals = [texts[j][a:b] for j, a, b in cs]
    nums = [amount(clean(s)) for s in vals]
    buyer = " ".join(t for t, m in zip(cleaned, msg) if not m["side"])
    seller = " ".join(t for t, m in zip(cleaned, msg) if m["side"])
    bcues = [bool(rx.search(buyer)) for rx in CUES]
    scues = [bool(rx.search(seller)) for rx in CUES]
    for i, ((j, a, b), v, n) in enumerate(zip(cs, vals, nums)):
        digits = re.sub(r"\D", "", v)
        zeros = len(digits) - len(digits.rstrip("0"))
        left = clean(texts[j][:a])
        right = clean(texts[j][b:])
        prev = cleaned[j - 1] if j else ""
        following = cleaned[j + 1] if j + 1 < len(msg) else ""
        alternatives = [(k, c, d) for k, c, d in cs if k == j and c < b and a < d]
        before = [x for x, (k, c, d) in zip(nums, cs) if k < j or (k == j and d <= a)]
        after = [x for x, (k, c, d) in zip(nums, cs) if k > j or (k == j and c >= b)]
        f = list(features(msg, j, a, b, cat).values())
        f += [
            len(cs),
            len(set(vals)),
            vals.count(v),
            nums.count(n),
            n,
            zeros,
            int(digits[:1] or 0),
            n == max(nums),
            n == min(nums),
            n % 50 == 0,
            1980 < n < 2030,
            len(alternatives),
            a - min(c for k, c, d in alternatives),
            max(d for k, c, d in alternatives) - b,
            len(before),
            len(after),
            left.endswith("за"),
            left.endswith("до"),
            left.endswith("по"),
            right.startswith("за"),
            right.startswith("."),
            v in prev,
            v in following,
            v in seller,
            v.endswith("."),
            v[-1:].isalpha(),
            "/" in v,
            v.count("-"),
            v.count(","),
            bool(MILLION.search(clean(v))),
            bool(THOUSAND.search(clean(v))),
        ]
        for others in (before, after):
            top = max(others, default=0)
            f += [
                n > top,
                n == top,
                n / (top or 1),
                any(x > 0 and x * 0.5 < n < x * 2 for x in others),
            ]
        f += bcues + scues
        for scope in (prev, following, left[-50:], right[:50]):
            f.extend(bool(rx.search(scope)) for rx in CUES)
        yield v, n, f


def prepare():
    rows, values, nums, x, y, ids, folds = [], [], [], [], [], [], []
    for i, (meta, cat, msg, gold) in enumerate(dataset(True)):
        fit = meta["part"] == "fit"
        rows.append((meta, cat, gold))
        for v, n, f in structural(cat, msg, candidates(msg)):
            values.append(v)
            nums.append(n)
            x.append(f)
            ids.append(i)
            folds.append(int(meta["fold"]) if fit else 4)
            y.append(int(fit and v == gold))
    return (
        rows,
        np.array(values),
        np.array(nums),
        np.array(x, np.float32),
        np.array(y),
        np.array(ids),
        np.array(folds),
    )


def summary(ids, values, nums, confidence):
    # Contrast the strongest different answer, higher amount, and later mention.
    result = np.empty((len(ids), 6), np.float32)
    starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    for lo, hi in zip(starts[:-1], starts[1:]):
        if hi == lo + 1:
            result[lo] = [-10, -10, -10, -10, -10, confidence[lo] + 10]
            continue
        v, n, c = values[lo:hi], nums[lo:hi], confidence[lo:hi]
        for j in range(len(v)):
            other = v != v[j]
            best = c[other].max(initial=-10)
            result[lo + j] = [
                best,
                c[n > n[j]].max(initial=-10),
                c[n < n[j]].max(initial=-10),
                c[j + 1 :][other[j + 1 :]].max(initial=-10),
                c[n == n[j]].max(initial=-10),
                c[j] - best,
            ]
    return result


def design(data, cache, outer, mode):
    rows, values, nums, x, y, ids, folds = data
    probes = np.zeros((len(ids), 2), np.float32)
    support = np.zeros((len(ids), 12), np.float32)
    for target in range(5):
        eligible = sorted(set(range(4)) - {outer, target})
        assert target not in eligible and outer not in eligible
        idx = np.where(folds == target)[0]
        probes[idx] = np.mean(
            [cache[f"pair{p}{q}"][idx] for p, q in itertools.combinations(eligible, 2)], axis=0
        )
        support[idx] = (
            cache["sims"][:, eligible][:, :, idx]
            .mean(axis=1)
            .transpose(1, 0, 2)
            .reshape(len(idx), 12)
        )
    parts = [x, probes[:, 0], summary(ids, values, nums, probes[:, 0])]
    if mode != "lexical":
        parts.append(support[:, :6])
    if mode in ("hybrid", "dialogue"):
        parts.extend([probes[:, 1], support[:, 6:], summary(ids, values, nums, probes[:, 1])])
    return np.column_stack(parts)


def fit(data, cache, mode):
    rows, values, nums, x, y, ids, folds = data
    scores = np.zeros(len(y))
    for outer in range(5):
        matrix = design(data, cache, outer, mode)
        train = (folds < 4) & (folds != outer)
        dest = folds == outer
        model = CatBoostClassifier(
            iterations=410,
            learning_rate=0.087,
            depth=6,
            l2_leaf_reg=2,
            random_seed=2027,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(matrix[train], y[train])
        scores[dest] = model.predict_proba(matrix[dest], thread_count=3)[:, 1]
        print(mode, outer, matrix.shape, round(time.monotonic() - start, 1), flush=True)
        if outer == 4:
            model.save_model(str(HERE / (mode + ".cbm")))
    record = [(0.0, "NONE")] * len(rows)
    for i, v, s in zip(ids, values, scores):
        if s > record[i][0]:
            record[i] = (s, v)
    with (HERE / (mode + ".csv")).open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["source", "row", "pred", "score", "best"])
        for (meta, cat, gold), (score, best) in zip(rows, record):
            threshold = 0.35 if cat == "Services" else 0.42
            w.writerow(
                [meta["source"], meta["row"], best if score >= threshold else "NONE", score, best]
            )


if __name__ == "__main__":
    require_hosted()
    start = time.monotonic()
    data = prepare()
    cache = dict(np.load(HERE / "retrieved.npz"))
    assert np.array_equal(data[-1], cache["fold"]) and np.array_equal(data[-2], cache["ids"])
    print("prepared", round(time.monotonic() - start, 1), flush=True)
    for mode in sys.argv[1:] or ["hybrid", "sparse", "lexical", "dialogue"]:
        if mode not in ("hybrid", "sparse", "lexical", "dialogue"):
            raise ValueError(mode)
        if mode == "dialogue":
            context = dict(np.load(HERE / "dialogue.npz"))
            assert np.array_equal(data[-1], context["fold"]) and np.array_equal(
                data[-2], context["ids"]
            )
            fit(data, context, mode)
        else:
            fit(data, cache, mode)
