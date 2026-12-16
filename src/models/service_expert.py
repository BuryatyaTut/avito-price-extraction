"""Services candidate expert. Requires group assignments and official CSVs, no ballots."""

import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.features import advanced, services
from src.features import context as context_features
from src.paths import DATA, GROUPS, WORK, require_hosted
from src.paths import SERVICES as D
from src.preprocessing import pipeline
from src.preprocessing import price_spans as spans
from src.preprocessing.expanded_spans import spans as new_spans

N = "NONE"


def dump(name, records):
    with (D / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def read():
    with (GROUPS).open() as f:
        assign = list(csv.DictReader(f))
    for src in ("train", "val", "test"):
        with (DATA / f"{src}.csv").open(encoding="utf8", newline="") as f:
            for a, r in zip(
                (a for a in assign if a["source"] == src), csv.DictReader(f), strict=True
            ):
                assert a["chat_id"] == r["chat_id"]
                if a["part"] == "drop":
                    continue
                if a["part"] != "fit" and r["vertical"] != "Services":
                    continue
                yield dict(
                    a,
                    vertical=r["vertical"],
                    payload=r["payload"],
                    target=r["target"] if a["part"] == "fit" else None,
                )


def heads(messages, wide=False):
    b, s = [], []
    for i, m in enumerate(messages):
        text = m["text"]
        seller = m["side"]
        for j, k in new_spans(text) if wide and not seller else spans.spans(text):
            if "<" in text[:j] and text[:j].rfind("<") > text[:j].rfind(">") and wide:
                continue
            x = text[j:k]
            (s if seller else b).append(pipeline.Mention(i, j, k, x, min(spans.amount(x), 1e15)))
    return b, s


def dense(msg, b, s, c, cat):
    args = (msg, c.i, c.start, c.end, cat)
    f = context_features.features(*args)
    f.update(pipeline.numeric(c, b, s))
    f.update(advanced.extra(*args))
    return list(f.values())


def transfer(rows):
    # The optional feature cache contains a label-free X block. Never read y or meta.
    digest = hashlib.sha256()
    for path in (
        DATA / "train.csv",
        Path(pipeline.__file__),
        Path(context_features.__file__),
        Path(spans.__file__),
        Path(pipeline.sparse_model.__file__),
        Path(advanced.__file__),
    ):
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    cached = WORK / ".cache" / ("train-" + digest.hexdigest()[:20] + ".npz")
    if cached.exists():
        with np.load(cached, allow_pickle=False) as data:
            X = data["X"]
            g = data["groups"]
    train = []
    labels = []
    idx = []
    groups = {r["group"] for r in rows if r["vertical"] == "Services"}
    for r in rows:
        if r["group"] in groups or r["part"] != "fit":
            continue
        msg = json.loads(r["payload"])
        b, s = heads(msg)
        if not b:
            continue
        if cached.exists():
            j = int(r["row"])
            lo, hi = np.searchsorted(g, [j, j + 1])
            assert hi - lo == len(b)
            idx.extend(range(lo, hi))
            if len(idx) <= 100:
                np.testing.assert_allclose(
                    X[lo:hi], np.array([dense(msg, b, s, c, r["vertical"]) for c in b], np.float32)
                )
        else:
            train.extend(dense(msg, b, s, c, r["vertical"]) for c in b)
        labels.extend(int(c.raw == r["target"]) for c in b)
    model = cat(190, 6, 2027)
    model.fit(X[idx] if cached.exists() else np.asarray(train, np.float32), labels)
    print("non-services transfer", len(labels), sum(labels), flush=True)
    return model


def cat(n, d, seed):
    return CatBoostClassifier(
        iterations=n,
        depth=d,
        learning_rate=0.095,
        border_count=48,
        l2_leaf_reg=4,
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )


PATTERNS = {
    "pay": r"заплачу|оплат|плачу|отдать|выдел|готов|предлагаю",
    "budget": r"бюдж|рассчитыв|улож|предел|потолок|не более|на руках|по деньгам",
    "do": r"смож|выполн|сдела|уклад|установ|давайте|готов|соглас|устроит",
    "reverse": r"продам|продать|продаю|выкуп|купите|скуп|отдам|возьмете|заберете|хочу за|забирай",
    "quote": r"указан|в объявлен|стоит|сколько|какая цен|получается|выходит|расчет|актуальн",
    "external": r"предложили|предлагал|другой|другие|другого|дешевле|других|говорили",
    "closed": r"купил|продан|продал|нашел|нашли|нашла|договорил|сделали|заказал|забрали|раньше|уже",
    "counter": r"дорого|дешевле|уступ|маловато|скину|торг|последн|миним|максим|край",
    "buyer_prompt": r"сколько хотите|цену|куплю|заберу|за сколько|оцени|почем|продаете",
    "accept": r"соглас|устраив|устроит|подход|договор|давайте|когда|прие[зх]",
    "fees": r"достав|комисси|скидк|доплат|залог|предоплат|аванс",
    "unit": r"за\s*(?:1\s*)?(?:ч[ае]|кв|км|шт|метр|единиц|смен|день)|тариф|ставк|в час",
    "reject": r"нет|не смогу|не получится|откаж|не интерес|не подходит|нереально|не могу|дорог",
}
RX = [re.compile(r"\b(?:" + p + ")") for p in PATTERNS.values()]


def flags(t):
    return [int(bool(rx.search(t))) for rx in RX]


def clean(t):
    return re.sub(r"\d+", "#", re.sub(r"<[^>]+>", " ", t.lower().replace("ё", "е")))


def represent(rows):
    raw = []
    structure = []
    texts = []
    owner = []
    prices = []
    head = []
    for j, r in enumerate(rows):
        msg = json.loads(r["payload"])
        b, s = heads(msg, True)
        if not b:
            continue
        t = [services.clean(m["text"]) for m in msg]
        buyer = " ".join(txt for m, txt in zip(msg, t) if not m["side"])
        seller = " ".join(txt for m, txt in zip(msg, t) if m["side"])
        global_f = flags(buyer) + flags(seller)
        for c in b:
            prev = " ".join(t[i] for i in range(max(0, c.i - 4), c.i) if msg[i]["side"])
            reply = " ".join(t[i] for i in range(c.i + 1, min(len(t), c.i + 5)) if msg[i]["side"])
            following = " ".join(t[i] for i in range(c.i + 1, len(t)) if not msg[i]["side"])
            line = t[c.i]
            local = line[max(0, c.start - 65) : c.start] + " PRICE " + line[c.end : c.end + 60]
            extra = services.features(line, c.start, c.end, prev, reply)
            st = (
                global_f
                + flags(local)
                + flags(prev)
                + flags(reply)
                + flags(following)
                + list(extra)
            )
            st.extend(
                [
                    int("?" in local),
                    len(line),
                    len(following),
                    len(c.raw),
                    c.i / max(len(t), 1),
                    len(t),
                ]
            )
            raw.append(dense(msg, b, s, c, "Services"))
            structure.append(st)
            texts.append(
                clean(prev[-90:] + " B " + local + " S " + reply[:90] + " B " + following[:60])
            )
            owner.append(j)
            prices.append(c.raw)
            head.append((j, c.i, c.start))
    return (
        np.array(raw, np.float32),
        np.array(structure, np.float32),
        np.array(texts),
        np.array(owner),
        np.array(prices),
        head,
    )


def aggregate(score, groups):
    best = np.zeros(groups.max() + 1)
    np.maximum.at(best, groups, score)
    return best[groups]


def logistic(x, labels, t, h, C=2):
    lr = LogisticRegression(C=C, max_iter=400, solver="liblinear", random_state=2027)
    return lr.fit(x[t], labels[t]).predict_proba(x[h])[:, 1]


def fit(rows, teacher):
    X, Z, T, owner, price, heads = represent(rows)
    print("Services rows, spans", len(rows), len(owner), flush=True)
    labels = np.array([rows[i]["target"] == x for i, x in zip(owner, price)])
    group = np.unique(heads, axis=0, return_inverse=True)[1]
    positive = aggregate(labels, group)
    transfer_p = teacher.predict_proba(X, thread_count=2)[:, 1]
    prior = aggregate(transfer_p, group)
    best = aggregate(transfer_p, owner)
    train = np.array([int(r["fold"]) if r["part"] == "fit" else -1 for r in rows])[owner]
    S = np.column_stack([X, Z, transfer_p, prior, best, transfer_p - best])
    P = {
        k: np.zeros(len(owner))
        for k in ("transfer", "direct", "structured", "hard", "hierarchy", "hybrid")
    }
    P["transfer"] = transfer_p
    for fold in [0, 1, 2, 3, -1]:
        t = (train >= 0) & (train != fold)
        h = train == fold
        assert not {rows[j]["group"] for j in owner[h]} & {rows[j]["group"] for j in owner[t]}
        print("fold", fold, "train", t.sum(), "eval", h.sum(), flush=True)
        for k, m, weights in [
            ("direct", X, None),
            ("structured", S, None),
            ("hard", S, 1.0 + 1.25 * ((~labels) & (transfer_p > 0.22)) + 0.55 * labels),
        ]:
            model = cat(165, 5, 2027)
            model.fit(m[t], labels[t], sample_weight=weights[t] if weights is not None else None)
            P[k][h] = model.predict_proba(m[h], thread_count=2)[:, 1]
        # Learn whether this numeric anchor is the qualifying price, collapsing suffixes.
        # Each anchor has equal weight regardless of the number of spellings.
        inv = 1 / np.bincount(group)[group]
        elig = cat(175, 5, 2028).fit(S[t], positive[t], sample_weight=inv[t])
        prob = np.zeros(len(group))
        prob[h] = elig.predict_proba(S[h], thread_count=2)[:, 1]
        a = aggregate(prob, group)
        # Exact boundary conditional on a correct anchor. Singletons are unambiguous.
        valid = t & (positive > 0)
        boundary = cat(120, 4, 2029).fit(S[valid], labels[valid])
        q = np.zeros(len(group))
        q[h] = boundary.predict_proba(S[h], thread_count=2)[:, 1]
        relative = q / np.maximum(np.bincount(group, weights=q)[group], 1e-8)
        P["hierarchy"][h] = (a * relative)[h]
        tf = TfidfVectorizer(
            ngram_range=(3, 5), analyzer="char", min_df=3, sublinear_tf=True, max_features=40000
        )
        tf.fit(T[t])
        lex = tf.transform(T)
        lexical = logistic(
            hstack(
                [
                    lex * 3,
                    csr_matrix(Z[:, :78] * 0.3),
                    csr_matrix(np.column_stack([transfer_p, prior, best])),
                ],
                format="csr",
            ),
            labels,
            t,
            h,
        )
        P["hybrid"][h] = (
            0.35 * P["structured"][h]
            + 0.25 * P["hard"][h]
            + 0.25 * P["hierarchy"][h]
            + 0.15 * lexical
        )
        if fold == -1:
            for name, m in [
                ("boundary", boundary),
                ("eligibility", elig),
                ("hard", model),
                ("transfer", teacher),
            ]:
                m.save_model(str(D / (name + ".cbm")))
    results = []
    for i, r in enumerate(rows):
        ix = np.flatnonzero(owner == i)
        item = dict(
            source=r["source"], row=r["row"], part=r["part"], fold=r["fold"], chat_id=r["chat_id"]
        )
        for key, p in P.items():
            top = ix[p[ix].argmax()] if len(ix) else None
            item[key] = price[top] if top is not None else N
            item[key + "_score"] = p[top] if top is not None else 0
        results.append(item)
    dump("raw_scores.csv", results)
    dump(
        "candidates.csv",
        [
            dict(source=rows[i]["source"], row=rows[i]["row"], price=price[j], score=P["hybrid"][j])
            for j, i in enumerate(owner)
        ],
    )
    for k in P:
        y = np.array([r["target"] for r in rows if r["part"] == "fit"])
        d = [r for r in results if r["part"] == "fit"]
        for threshold in (0.25, 0.35, 0.45):
            p = np.array([r[k] if r[k + "_score"] >= threshold else N for r in d])
            tp = ((p == y) & (p != N)).sum()
            print(
                k,
                threshold,
                tp,
                (p != N).sum(),
                (y != N).sum(),
                2 * tp / ((p != N).sum() + (y != N).sum()),
                flush=True,
            )


def main():
    before = time.monotonic()
    rows = list(read())
    teacher = transfer(rows)
    fit([r for r in rows if r["vertical"] == "Services"], teacher)
    print("elapsed", time.monotonic() - before)


if __name__ == "__main__":
    require_hosted()
    main()
