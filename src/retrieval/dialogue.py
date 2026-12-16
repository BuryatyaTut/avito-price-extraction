"""Add two-sided seller context to the candidate embedding, preserving numeric shape."""

import re
import time

import numpy as np

from src.paths import require_hosted
from src.retrieval import data, retrieve
from src.retrieval.data import HERE, clean, mask
from src.retrieval.retrieve import arrays, normalize, probes


def phrase(msg, j, a, b):
    s = msg[j]["text"]
    prev = next((clean(t["text"]) for t in reversed(msg[:j]) if t["side"] and clean(t["text"])), "")
    nxt = next((clean(t["text"]) for t in msg[j + 1 :] if t["side"] and clean(t["text"])), "")
    value = re.sub(r"\d+", lambda x: "1" + "0" * min(len(x[0]) - 1, 6), clean(s[a:b]))
    local = f"{mask(s[:a])[-55:]} [MASK] {value} {mask(s[b:])[:55]}"
    return f"{mask(prev)[-75:]} [SEP] {local} [SEP] {mask(nxt)[:75]}"


if __name__ == "__main__":
    require_hosted()
    from scipy.sparse import hstack

    data.encode(dialogue=phrase)
    retrieve.start = time.monotonic()
    char, form, ctx, dense, cats, fold, y, ids = arrays()
    del dense
    cls, mark = np.split(np.load(HERE / "dialogue.npy"), 2, axis=1)
    dense = np.hstack([normalize(cls) * 0.65, normalize(mark) * np.sqrt(1 - 0.65**2)])
    sims = retrieve.knn(
        normalize(hstack([char, form * 0.48], format="csr")), dense, cats, fold, y, ids
    )
    probs = probes(hstack([char, form * 0.68, ctx * 0.85], format="csr"), dense, fold, y)
    np.savez(HERE / "dialogue.npz", sims=sims, fold=fold, ids=ids, **probs)
