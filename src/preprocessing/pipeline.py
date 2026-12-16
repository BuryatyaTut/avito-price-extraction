"""One row per buyer candidate, grouped by the source CSV row, never by ID."""

import csv
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src.features import advanced
from src.features import context as context_features
from src.models import sparse as sparse_model
from src.paths import WORK as ROOT
from src.paths import require_hosted
from src.preprocessing import price_spans as spans


@dataclass
class Dataset:
    X: np.ndarray
    names: list[str]
    groups: np.ndarray
    y: np.ndarray
    texts: list[str]
    candidates: list[str]
    ids: list[str]
    verticals: list[str]
    targets: list[str]


class Mention(NamedTuple):
    i: int
    start: int
    end: int
    raw: str
    value: float


def numeric(c: Mention, buyers: list[Mention], sellers: list[Mention]) -> dict:
    """Compare only disjoint spans. A suffix variant is not a competing bid."""
    before, after, overlapping = [], [], []
    for other in buyers:
        if other.i < c.i or (other.i == c.i and other.end <= c.start):
            before.append(other.value)
        elif other.i > c.i or (other.i == c.i and other.start >= c.end):
            after.append(other.value)
        elif other != c:
            overlapping.append(other)
    value = c.value
    earlier = [s.value for s in sellers if s.i < c.i]
    later = [s.value for s in sellers if s.i > c.i]
    digits = "".join(ch for ch in c.raw if ch.isdecimal())
    f = {
        "amount": value,
        "zeros": len(digits) - len(digits.rstrip("0")),
        "scale": value / max(float(digits or "1"), 1),
        "year": 1900 <= value <= 2035,
        "fraction": value % 1 != 0,
        "buyer_count": len(buyers),
        "seller_count": len(sellers),
        "overlap": len(overlapping),
        "extends_left": max((c.start - o.start for o in overlapping), default=0),
        "extends_right": max((o.end - c.end for o in overlapping), default=0),
        "extra_length": len(c.raw) - max((len(o.raw) for o in overlapping), default=0),
        "overlap_larger": any(o.value > value for o in overlapping),
        "overlap_equal": any(o.value == value for o in overlapping),
        "repeated": sum(o.raw == c.raw for o in buyers) - 1,
    }
    for key, values in (
        ("earlier", before),
        ("later", after),
        ("other", before + after),
        ("seller_before", earlier),
        ("seller_after", later),
    ):
        high = max(values, default=0)
        low = min(values, default=0)
        f[key + "_count"] = len(values)
        f[key + "_max"] = high
        f[key + "_min"] = low
        f[key + "_larger"] = high > value
        f[key + "_equal"] = value in values
        f[key + "_ratio"] = value / high if high else 0
        # A buyer can quote "15" in response to "17 тысяч".
        f[key + "_near"] = min(
            (min(abs(1 - value * factor / v) for factor in (0.001, 1, 1000)) for v in values if v),
            default=-1,
        )
    return f


def build(path: Path) -> Dataset:
    ids, verticals, targets = [], [], []
    dense, groups, labels, texts, candidates = [], [], [], [], []
    names = []
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row, record in enumerate(csv.DictReader(src)):
            ids.append(record["chat_id"])
            vertical = record["vertical"]
            verticals.append(vertical)
            target = record.get("target", "NONE")
            targets.append(target)
            messages = json.loads(record["payload"])
            buyers, sellers = [], []
            for i, message in enumerate(messages):
                text = message["text"]
                dest = sellers if message["side"] else buyers
                for start, end in spans.spans(text):
                    raw = text[start:end]
                    # Bound extreme digit runs before casting to float32.
                    dest.append(Mention(i, start, end, raw, min(spans.amount(raw), 1e15)))
            for c in buyers:
                args = (messages, c.i, c.start, c.end, vertical)
                row_features = context_features.features(*args)
                row_features.update(numeric(c, buyers, sellers))
                row_features.update(advanced.extra(*args))
                if not names:
                    names = list(row_features)
                dense.append(np.fromiter((row_features[k] for k in names), dtype=np.float32))
                texts.append(sparse_model.encode(*args))
                groups.append(row)
                candidates.append(c.raw)
                labels.append(c.raw == target)
    X = np.stack(dense) if dense else np.empty((0, 0), dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite candidate feature")
    return Dataset(
        X,
        names,
        np.asarray(groups, dtype=np.int32),
        np.asarray(labels, dtype=np.uint8),
        texts,
        candidates,
        ids,
        verticals,
        targets,
    )


def load(split: str) -> Dataset:
    """Use only plain UTF-8 JSON and numeric arrays in the local cache."""
    if split not in ("train", "val", "test"):
        raise ValueError("Expected train, val or test")
    data = ROOT / "data" / f"{split}.csv"
    digest = hashlib.sha256()
    for path in (
        data,
        Path(__file__),
        Path(context_features.__file__),
        Path(spans.__file__),
        Path(sparse_model.__file__),
        Path(advanced.__file__),
    ):
        with path.open("rb") as src:
            digest.update(hashlib.file_digest(src, "sha256").digest())
    cache = ROOT / ".cache" / f"{split}-{digest.hexdigest()[:20]}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            meta = json.loads(arrays["meta"].tobytes())
            return Dataset(X=arrays["X"], groups=arrays["groups"], y=arrays["y"], **meta)

    ds = build(data)
    meta = {k: v for k, v in vars(ds).items() if isinstance(v, list)}
    encoded = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode(), dtype=np.uint8)
    cache.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
        np.savez(tmp, X=ds.X, groups=ds.groups, y=ds.y, meta=encoded)
    Path(tmp.name).replace(cache)
    return ds


if __name__ == "__main__":
    require_hosted()
    for split in ("train", "val", "test"):
        ds = load(split)
        print(
            f"{split}: {len(ds.ids)} chats, {len(ds.candidates)} candidates, "
            f"{len(ds.names)} features, {len(set(ds.groups))} chats with candidates",
            flush=True,
        )
        if split != "test":
            covered = set(ds.groups[ds.y == 1])
            for vertical in sorted(set(ds.verticals)):
                positives = {
                    i
                    for i, v in enumerate(ds.verticals)
                    if v == vertical and ds.targets[i] != "NONE"
                }
                hits = len(covered & positives)
                print(
                    f"  {vertical} exact coverage {hits}/{len(positives)} "
                    f"({hits / max(len(positives), 1):.2%})",
                    flush=True,
                )
