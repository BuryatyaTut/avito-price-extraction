"""Combine verified private decisions and check every final price against the buyer."""

import csv
import hashlib
import io
import json

from src.evaluation.verify import EXPECTED, verify
from src.paths import DATA, REVIEWS, WORK
from src.preprocessing.price_spans import spans
from src.reasoning import assess, guard, refine
from src.reasoning.intent.choose import (
    ADDITIONAL_CHECKS,
    REALTY_RULES,
    SERVICE_RULES,
    pick,
)
from src.reasoning.intent.extend import table

REVIEW_DIGEST = "75d2a26c61d2074cad309a6bb687be829e4877f4bc1e272fa5cd113b77e1c6bf"
SUBMISSION_DIGEST = "bcaf17767b13f5c19ec45e192a5768839ab08790da19e77b90df9689916bec25"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def replay():
    """Apply the two rounds of review to the previous submission."""
    base, lookup, tasks = assess.load()
    packets = refine.packets(tasks, (REVIEWS / "packets/second.jsonl").read_bytes())
    first = assess.read_votes(tasks, False)
    batch = assess.read_votes(packets, False, REVIEWS / "votes2")
    second = {str(packets[key]["i"]): value for key, value in batch.items()}

    test = base["test"]
    checks = guard.predict("test", base, lookup, first, tasks)
    selected = [row["old"] for row in test]
    for i, (key, choices, _) in lookup["test"].items():
        category = test[i]["cat"]
        if category == "Goods":
            selected[i] = refine.decide(
                category, selected[i], choices, first[key], second.get(key)
            )["typed"]
        elif category == "Transport":
            selected[i] = checks["revision"][i]
        elif category == "Realty":
            selected[i] = checks["price"][i]
            index, confidence = first[key]
            other, certainty = second.get(key, (0, 0))
            if selected[i] == "NONE" and index == other > 0 and min(confidence, certainty) >= 2:
                selected[i] = choices[index]

    result = [(row["id"], price) for row, price in zip(test, selected, strict=True)]
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows([assess.HEADER, *result])
    if hashlib.sha256(buffer.getvalue().encode()).hexdigest() != REVIEW_DIGEST:
        raise ValueError("Unexpected change after the two review rounds")
    return result, {i: options for i, (_, options, _) in lookup["test"].items()}


def build():
    """Recover a missing price only when both methods agree and the buyer wrote it."""
    reviewed, options = replay()
    proposals = []
    for path in ("models/tiny808_-1/pred.csv", "retrieval/hybrid.csv"):
        prices = {int(r["row"]): r["pred"] for r in rows(WORK / path) if r["source"] == "test"}
        assert set(prices) == set(range(EXPECTED))
        proposals.append(prices)

    for i, row in enumerate(rows(DATA / "test.csv")):
        chat_id, price = reviewed[i]
        assert chat_id == row["chat_id"]
        reader, retrieved = (p[i] for p in proposals)
        if price == "NONE" and reader == retrieved != "NONE" and reader not in options.get(i, ()):
            buyer = [m["text"] for m in json.loads(row["payload"]) if m["side"] is False]
            if not any(reader == text[a:b] for text in buyer for a, b in spans(text)):
                assert any(reader in text for text in buyer)
                price = reader
        yield chat_id, price


def current():
    """Apply chronology and transaction context, checking order at every join."""
    recovered = list(build())
    reference = rows(WORK / "reports/original/answer.csv")
    assert recovered == [(row["chat_id"], row["target_price"]) for row in reference]
    decisions, _, _ = table()
    test = [r for r in decisions if r["split"] == "test"]
    inputs = rows(DATA / "test.csv")
    rules = SERVICE_RULES + REALTY_RULES
    for i, ((chat_id, price), decision, raw) in enumerate(
        zip(recovered, test, inputs, strict=True)
    ):
        assert chat_id == decision["chat_id"] == raw["chat_id"] and not decision["target"]
        assert i == int(decision["index"]) and decision["repair"] == price
        final = pick(decision, rules + ADDITIONAL_CHECKS)
        assert final == pick(decision, rules)
        assert final == decision["base"] or decision["vertical"] == "Services"
        yield chat_id, final


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    dest = WORK / "answer.csv"
    with dest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(assess.HEADER)
        writer.writerows(current())
    counts, digest = verify(dest, DATA / "test.csv")
    if digest != SUBMISSION_DIGEST:
        raise ValueError("Unexpected submission digest")
    print("Verified buyer prices", sum(bucket["prices"] for bucket in counts.values()))


if __name__ == "__main__":
    main()
