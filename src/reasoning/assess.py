"""Verify the mapping between the previous predictions and blind review tasks."""

import csv
import io
import json
from hashlib import sha256

from src.paths import REVIEWS, WORK

PREVIOUS = WORK / "previous" / "answer.csv"
PREVIOUS_HASH = "b7e1ff352923fc486f3be96b79d68548193d0164caefb8925b60b1a406415c59"
DIGESTS = {
    "base.json": "a3c58cea9cd0d843a6e1690c9ccc113af4cc4362b2ff0fbc7560e08ad0a9a9de",
    "index.json": "2729b0c60fe2c58e41d627a9834ebf67067f2ad93b5540a0e5a69f762289bee0",
    "tasks.jsonl": "599b3ce6adae656e4eadd15f22e0e7cf3d0af99b8ccd76ba175591228ba867e7",
}
SPLITS = ("val", "39", "172", "test")
HEADER = ["chat_id", "target_price"]


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read_votes(tasks, partial, folder=REVIEWS / "votes"):
    votes = {}
    for path in sorted(folder.glob("*.json")):
        batch = json.loads(path.read_bytes(), object_pairs_hook=unique)
        if not isinstance(batch, dict) or votes.keys() & batch.keys():
            raise ValueError(f"Invalid or overlapping vote batch {path.name}")
        for key, pair in batch.items():
            if (
                key not in tasks
                or not isinstance(pair, list)
                or len(pair) != 2
                or any(type(x) is not int for x in pair)
                or not 0 <= pair[0] < len(tasks[key]["candidates"])
                or pair[1] not in (1, 2, 3)
            ):
                raise ValueError(f"Invalid vote in {path.name} for {key}")
        votes.update(batch)
    if not partial and votes.keys() != tasks.keys():
        raise ValueError(f"Missing {len(tasks) - len(votes)} votes")
    return votes


def checked(name):
    data = (REVIEWS / "packets" / name).read_bytes()
    if sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Changed packet file {name}")
    return data


def load():
    base = json.loads(checked("base.json"), object_pairs_hook=unique)
    index = json.loads(checked("index.json"), object_pairs_hook=unique)
    tasks = {}
    for i, line in enumerate(checked("tasks.jsonl").splitlines(), 1):
        task = json.loads(line, object_pairs_hook=unique)
        if task["i"] != i or task["candidates"][0] != "NONE":
            raise ValueError(f"Invalid task {i}")
        tasks[str(i)] = task
    if set(base) != set(SPLITS) or tasks.keys() != index.keys():
        raise ValueError("Mismatched splits or task IDs")
    lookup = {s: {} for s in SPLITS}
    for key, refs in index.items():
        choices = tasks[key]["candidates"]
        for ref in refs:
            s, r, probs = ref["split"], ref["row"], ref["probs"]
            row = base[s][r]
            if (
                r < 0
                or r in lookup[s]
                or row["cat"] != tasks[key]["cat"]
                or row["cat"] == "Services"
                or row["old"] not in choices
                or "blend" not in probs
                or any(len(v) != len(choices) for v in probs.values())
            ):
                raise ValueError(f"Invalid mapping for task {key}")
            lookup[s][r] = (key, choices, probs)
    raw = PREVIOUS.read_bytes()
    if sha256(raw).hexdigest() != PREVIOUS_HASH:
        raise ValueError("Changed previous submission")
    csv_rows = list(csv.reader(io.StringIO(raw.decode(), newline=""), strict=True))
    if csv_rows != [HEADER] + [[str(row["id"]), row["old"]] for row in base["test"]]:
        raise ValueError("Test order or predictions differ from the previous submission")
    return base, lookup, tasks
