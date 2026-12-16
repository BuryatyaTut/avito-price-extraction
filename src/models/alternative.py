"""Directional lexical model over sparse_model.encode records."""

import re

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

_RUN = re.compile(r"#+")
_PRICE = re.compile(r"\[[^\]]*\]")


def _features(row):
    chars, _, meta = row.partition("\t")
    # Price-independent fragments generalize e.g. «за 5» to «за 1.5 млн».
    window = _PRICE.sub("¤", chars, count=1)
    for n in (3, 4, 5):
        for i in range(len(window) - n + 1):
            yield "c:" + window[i : i + n]

    previous = {}
    for item in meta.split():
        name, sep, word = item.partition(":")
        if sep and name in ("L", "R", "prevS", "nextS", "prevB", "nextB"):
            if "_" in word:
                continue
            yield item
            stem = word[:4]
            yield name + ":stem:" + stem
            if name in previous:
                yield name + ":pair:" + previous[name] + "/" + stem
            previous[name] = stem
            if name in ("L", "R"):
                yield "buyer:" + stem
            if name == "nextS":
                yield "response:" + word[:3]
        else:
            field, _, value = item.partition("=")
            if field in ("lform", "rform", "shape", "compact"):
                yield field + "=" + _RUN.sub("#", value)
            else:
                yield item


def fit_predict(train: list[str], y: np.ndarray, test: list[str]) -> np.ndarray:
    if not len(test):
        return np.empty(0)
    if not len(y) or np.all(y == y[0]):
        return np.full(len(test), float(y[0]) if len(y) else 0.0)

    vectorizer = CountVectorizer(
        analyzer=_features, binary=True, dtype=np.float64, min_df=4 if len(train) >= 5000 else 1
    )
    x = vectorizer.fit_transform(train)
    model = LogisticRegression(solver="liblinear", C=0.25, tol=0.001, random_state=17)
    model.fit(x, y)
    return model.predict_proba(vectorizer.transform(test))[:, 1]
