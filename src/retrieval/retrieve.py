"""Cross-fitted lexical probes and same-category retrieval features."""

import itertools
import re
import time

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from src.paths import require_hosted
from src.retrieval.data import HERE, candidates, dataset, mask, phrase


def strings(cat, msg, j, a, b):
    s = msg[j]["text"]
    p, v, q = map(mask, (s[:a], s[a:b], s[b:]))
    local = "^" + p[-40:] + "[" + v + "]" + q[:40] + "$"
    d = re.sub(r"\D", "", s[a:b])
    z = len(d) - len(d.rstrip("0"))
    pre = ["^"] + re.findall(r"\w+|[^\s]", p)
    post = re.findall(r"\w+|[^\s]", q) + ["$"]
    forms = [
        "v" + v,
        "length" + str(len(d)),
        "zeros" + str(z),
        "prev" + pre[-1],
        "next" + post[0],
        "p" + pre[-1] + v,
        "n" + v + post[0],
        "lenzero" + str((len(d), z)),
    ]
    context = []
    for side, words in [("left", pre[-9:]), ("right", post[:9])]:
        context.extend(side + w for w in words)
        context.extend(side + w1 + "~" + w2 for w1, w2 in zip(words, words[1:]))
    for k in (j - 1, j + 1):
        if 0 <= k < len(msg):
            m = msg[k]
            context.extend(str(k - j) + str(m["side"]) + w for w in mask(m["text"]).split()[:12])
    return local, forms, context


def arrays():
    local, form, ctx, cats, folds, y, ids, chunks = [], [], [], [], [], [], [], []
    for i, (meta, cat, msg, gold) in enumerate(dataset(True)):
        fit = meta["part"] == "fit"
        for j, a, b in candidates(msg):
            excerpt, f, c = strings(cat, msg, j, a, b)
            local.append(excerpt)
            form.append(f)
            ctx.append(c + [cat] + [cat + w for w in f])
            cats.append(cat)
            folds.append(int(meta["fold"]) if fit else 4)
            ids.append(i)
            y.append(int(fit and msg[j]["text"][a:b] == gold))
            chunks.append(phrase(msg[j], a, b))

    # Stateless hashing keeps held-out corpora out of vocabulary and IDF estimation.
    def block(documents, **kw):
        return HashingVectorizer(
            n_features=2**17, dtype=np.float32, binary=True, alternate_sign=False, **kw
        ).transform(documents)

    char = block(local, analyzer="char", ngram_range=(3, 4))
    form = block(form, analyzer=lambda x: x)
    ctx = block(ctx, analyzer=lambda x: x)
    dense = np.load(HERE / "vectors.npy")
    assert len(dense) == len(ids)
    cls, mark = np.split(dense, 2, axis=1)
    dense = np.hstack([normalize(cls) * 0.8, normalize(mark) * 0.6])
    return char, form, ctx, dense, np.array(cats), np.array(folds), np.array(y), np.array(ids)


def knn(sparse, dense, cats, fold, y, ids):
    # Each query gets independent support from each eligible inner fold.
    k = 20
    output = np.zeros((2, 4, len(ids), 6), np.float32)
    for cat in sorted(set(cats)):
        for f in range(4):
            train = np.where((cats == cat) & (fold == f))[0]
            test = np.where((cats == cat) & (fold != f))[0]
            xt = sparse[train].T.tocsr()
            dt = dense[train].T
            for b in range(0, len(test), 384):
                r = test[b : b + 384]
                base = (sparse[r] @ xt).toarray()
                mix = base * 0.42 + (dense[r] @ dt) * 0.58
                for m, sim in enumerate((base, mix)):
                    top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
                    score = np.take_along_axis(sim, top, axis=1)
                    label = y[train[top]]
                    weight = np.exp(16 * (score - score.max(1)[:, None]))
                    pos, neg = (score * label).max(1), (score * (1 - label)).max(1)
                    output[m, f, r, :] = np.column_stack(
                        [
                            pos,
                            neg,
                            pos - neg,
                            label.mean(1),
                            (weight * label).sum(1) / weight.sum(1),
                            score.mean(1),
                        ]
                    )
        print(cat, "knn", round(time.monotonic() - start, 1), flush=True)
    return output


def probes(sparse, dense, fold, y):
    # Each outer training row is scored by a probe fit on the two other inner folds.
    out = {}
    for p, q in itertools.combinations(range(4), 2):
        train = (fold == p) | (fold == q)
        pred = []
        for x, C in ((sparse, 3.0), (dense, 18.0)):
            model = LogisticRegression(
                solver="liblinear", C=C, max_iter=150, random_state=2027, tol=0.001
            )
            model.fit(x[train], y[train])
            pred.append(model.decision_function(x))
        out[f"pair{p}{q}"] = np.stack(pred, axis=1).astype("float32")
        print(p, q, "probes", round(time.monotonic() - start, 1), flush=True)
    return out


if __name__ == "__main__":
    require_hosted()
    start = time.monotonic()
    char, form, ctx, dense, cats, fold, y, ids = arrays()
    print("loaded", time.monotonic() - start, flush=True)
    sims = knn(normalize(hstack([char, form * 0.48], format="csr")), dense, cats, fold, y, ids)
    probs = probes(hstack([char, form * 0.68, ctx * 0.85], format="csr"), dense, fold, y)
    np.savez(HERE / "retrieved.npz", sims=sims, fold=fold, ids=ids, **probs)
