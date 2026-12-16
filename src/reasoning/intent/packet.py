"""Merge the stored chronology edits and load the cited messages."""

import csv
import hashlib
import json
import re

from src.evaluation.common import read
from src.paths import DATA, WORK


def base():
    saved = WORK / "predictions/experimental_base.csv"
    assert (
        hashlib.sha256(saved.read_bytes()).hexdigest()
        == "dbe61d892baed7c67cdbef7b99b9944e11fa4bb8d29258523416303a47894111"
    )
    data = read("evidence/decisions.csv")
    edits = {
        (r["split"], r["source_row"]): r
        for r in read("chronology/refined_edits.csv")
        if r["policy"] == "with_time"
    }
    for r in data:
        edit = edits.get((r["split"], r["index"]))
        if edit:
            assert r["repair"] == edit["before"]
        r["base"] = edit["after"] if edit else r["repair"]
    assert [(r["chat_id"], r["base"]) for r in data if r["split"] == "test"] == [
        (r["chat_id"], r["target_price"]) for r in read(saved)
    ]
    return data


def messages(data):
    out = {}
    for s in ("train", "val", "test"):
        needed = {
            int(x["index"])
            for x in data
            if x["source"] == s and x["vertical"] in ("Services", "Realty")
        }
        with (DATA / f"{s}.csv").open(newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                if i in needed:
                    out[s, i] = json.loads(r["payload"])
    return out


def clean(t):
    return re.sub(
        r"\s+", " ", re.sub(r"<[^>]+>|\\u[0-9A-Fa-f]{4}|(?<!\d)\+?\d{10,}(?!\d)", "…", t)
    ).strip()
