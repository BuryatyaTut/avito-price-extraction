"""Linear model for exact spans. All vocabulary and IDF estimates are fold-local."""

import re

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

_DIGITS = re.compile(r"\d+")
_TOKEN = re.compile(r"[a-zа-я]+|#+|[^\s]")
_SPACE = re.compile(r"\s+")


def _clean(text):
    return _SPACE.sub(" ", text.lower().replace("ё", "е"))


def _tokens(text):
    return _TOKEN.findall(_DIGITS.sub("#", text))


def _context(prefix, tokens):
    for word in tokens:
        yield prefix + word
    for a, b in zip(tokens, tokens[1:]):
        yield prefix + a + "_" + b


def encode(messages: list[dict], i: int, start: int, end: int, vertical: str) -> str:
    """Encode a buyer span using offsets in the original, unnormalized text."""
    text = messages[i]["text"]
    left, span, right = map(_clean, (text[:start], text[start:end], text[end:]))
    shape = re.sub(r"\d", "#", span)
    # Character n-grams see whitespace, attached suffixes and split digit groups.
    chars = (
        _DIGITS.sub("#", "^" + left)[-23:]
        + "["
        + shape[:32]
        + "]"
        + _DIGITS.sub("#", right + "$")[:23]
    )
    before = ["^"] + _tokens(left[-128:])
    after = _tokens(right[:128]) + ["$"]
    digits = "".join(_DIGITS.findall(span))
    suffix = re.search(r"[a-zа-я₽$€]*$", span).group()
    length = str(min(len(digits), 10))
    zeros = str(min(len(digits) - len(digits.rstrip("0")), 5))
    form = shape.replace(" ", "")[:32]
    features = [
        "category=" + vertical,
        "shape=" + shape.replace(" ", "_")[:32],
        "compact=" + form,
        "suffix=" + suffix,
        "length=" + length,
        "zeros=" + zeros,
        "size=" + length + "/" + zeros,
        "initial=" + digits[:1],
        "small=" + (digits if len(digits) <= 2 else "-"),
        "left=" + before[-1],
        "right=" + after[0],
        "pair=" + before[-1] + "/" + after[0],
        "begin=" + "_".join(before[-2:]),
        "end=" + "_".join(after[:2]),
        "lform=" + before[-1] + "/" + form,
        "rform=" + form + "/" + after[0],
        "lsuffix=" + before[-1] + "/" + suffix,
        "rsuffix=" + suffix + "/" + after[0],
        "other=" + str(min(4, len(_DIGITS.findall(left + " " + right)))),
        "words=" + str(min(10, len(before) + len(after) - 2)),
        "turn=" + str(min(i, 4)),
        "last=" + str(i == len(messages) - 1),
    ]
    features.extend(vertical + "/" + f for f in features[2:11])
    features.extend(_context("L:", before[-9:]))
    features.extend(_context("R:", after[:9]))
    for j, prefix in ((i - 1, "prev"), (i + 1, "next")):
        if 0 <= j < len(messages):
            turn = messages[j]
            prefix += "S:" if turn["side"] else "B:"
            context = _clean(turn.get("text") or "")
            features.append(prefix + "present")
            features.extend(prefix + w for w in _tokens(context[:96])[:8])
            if digits and digits in _DIGITS.findall(context):
                features.append(prefix + "repeated")
    return chars + "\t" + " ".join(features)


def fit_predict(train: list[str], y: np.ndarray, test: list[str]) -> np.ndarray:
    """Estimate P(exact target span), fitting only on the supplied training fold."""
    if not len(test):
        return np.empty(0)
    if not len(y) or np.all(y == y[0]):
        return np.full(len(test), float(y[0]) if len(y) else 0.0)

    train_blocks, test_blocks = [], []
    for field, options in enumerate(
        (
            dict(analyzer="char", ngram_range=(2, 4)),
            dict(tokenizer=str.split, token_pattern=None),
        )
    ):
        vectorizer = TfidfVectorizer(
            **options,
            lowercase=False,
            binary=True,
            dtype=np.float32,
            min_df=4 if len(train) >= 5000 else 1,
        )
        train_blocks.append(vectorizer.fit_transform(row.split("\t", 1)[field] for row in train))
        test_blocks.append(vectorizer.transform(row.split("\t", 1)[field] for row in test))
        del vectorizer
    train_matrix = hstack(train_blocks, format="csr")
    del train_blocks
    test_matrix = hstack(test_blocks, format="csr")
    del test_blocks
    model = SGDClassifier(
        loss="log_loss",
        random_state=17,
        average=True,
        max_iter=20,
        tol=None,
        alpha=1 / (8 * len(train)),
        learning_rate="invscaling",
        eta0=1.0,
        power_t=0.2,
    )
    model.fit(train_matrix, y)
    return model.predict_proba(test_matrix)[:, 1]
