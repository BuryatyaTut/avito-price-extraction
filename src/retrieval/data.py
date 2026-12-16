"""Generate exact hypotheses and frozen sentence vectors without consulting targets."""

import csv
import json
import re
import time

import numpy as np

from src.paths import DATA, GROUPS, RUBERT, require_hosted
from src.paths import RETRIEVAL as HERE
from src.preprocessing.expanded_spans import spans


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def dataset(labels=False):
    manifest = iter(read(GROUPS))
    for src in ["train", "val", "test"]:
        for i, row in enumerate(read(DATA / f"{src}.csv")):
            meta = next(manifest)
            assert (src, str(i), row["chat_id"]) == (meta["source"], meta["row"], meta["chat_id"])
            part = meta["part"]
            if part == "drop":
                continue
            gold = row["target"] if labels and part in ("fit", "val") else None
            yield meta, row["vertical"], json.loads(row["payload"]), gold
    assert next(manifest, None) is None


def clean(text):
    return " ".join(re.sub(r"<[^>]+>|\\u[0-9a-f]{4}", " ", text.lower().replace("ё", "е")).split())


def mask(text):
    return re.sub(r"\d+", "#", clean(text))


def candidates(messages):
    return [(j, a, b) for j, m in enumerate(messages) if not m["side"] for a, b in spans(m["text"])]


def phrase(m, a, b):
    s = m["text"]
    return mask(s[:a])[-90:] + " [MASK] " + mask(s[a:b]) + " " + mask(s[b:])[:90]


def encode(dialogue=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    t = time.monotonic()
    documents = [
        (dialogue(msg, j, a, b) if dialogue else phrase(msg[j], a, b))
        for _, _, msg, _ in dataset()
        for j, a, b in candidates(msg)
    ]
    print(len(documents), "phrases", len(set(documents)), "distinct", flush=True)
    vocab = dict.fromkeys(documents)
    texts = sorted(vocab, key=len)
    modelpath = RUBERT
    tok = AutoTokenizer.from_pretrained(modelpath, local_files_only=True)
    model = AutoModel.from_pretrained(modelpath, local_files_only=True, use_safetensors=True).eval()
    with torch.inference_mode():
        for i in range(0, len(texts), 96):
            batch = texts[i : i + 96]
            data = tok(batch, max_length=64, padding=True, truncation=True, return_tensors="pt")
            h = model(**data).last_hidden_state
            marker = (data["input_ids"] == tok.mask_token_id).int().argmax(dim=1)
            both = torch.cat([h[:, 0], h[torch.arange(len(batch)), marker]], dim=1)
            vocab.update(zip(batch, both.numpy()))
            if i % 4800 == 0:
                print(i, round(time.monotonic() - t, 2), flush=True)
    np.save(
        HERE / ("dialogue.npy" if dialogue else "vectors.npy"),
        np.array([vocab[s] for s in documents], dtype=np.float32),
    )
    print("done", time.monotonic() - t)


if __name__ == "__main__":
    require_hosted()
    encode()
