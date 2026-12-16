"""Check the second review round and apply confidence and agreement rules."""

import json
from hashlib import sha256

from src.reasoning.assess import unique

SECOND_HASH = "422038901e7b90f7e3018ca7dd9e5e99c561132c20dce078dfaa4876ca025b0d"


def packets(tasks, raw):
    if sha256(raw).hexdigest() != SECOND_HASH:
        raise ValueError("Second packet digest changed")
    result, seen = {}, set()
    for j, line in enumerate(raw.splitlines(), 1):
        packet = json.loads(line, object_pairs_hook=unique)
        key = str(packet["i"])
        if (
            packet["j"] != j
            or key in seen
            or key not in tasks
            or any(packet.get(k) != v for k, v in tasks[key].items())
        ):
            raise ValueError(f"Second packet {j} not aligned")
        seen.add(key)
        result[str(j)] = packet
    return result


def decide(cat, old, choices, first, second):
    j, c = first
    k, d = second if second is not None else (None, 0)
    agree = j == k
    disagree = second is not None and not agree
    pair = agree and min(c, d) >= 2
    new = choices[j]

    consensus = new if pair or (second is None and c == 3) else old
    if agree or (c == 3 and d < 3):
        arbitrate = new
    elif d == 3 and c < 3:
        arbitrate = choices[k]
    else:
        arbitrate = old
    if d == 3:
        preferred = choices[k]
    elif c == 3 and not (disagree and d >= 2):
        preferred = new
    else:
        preferred = old

    accept = c == 3 or pair
    if cat == "Goods" and j and old != "NONE":
        accept = c == 3 and not disagree
    elif cat == "Realty" and j:
        accept = c >= 2 and not disagree
    elif cat == "Transport" and j:
        accept |= c >= 2 and agree
    return dict(
        consensus=consensus, arbitrate=arbitrate, second=preferred, typed=new if accept else old
    )
