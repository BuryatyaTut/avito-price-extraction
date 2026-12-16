"""Independently verify a Stepik answer with only the Python standard library."""

import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = 3349
VERTICALS = ("Goods", "Realty", "Services", "Transport")


def verify(answer=ROOT / "private" / "answer.csv", test=ROOT / "data" / "test.csv"):
    """Read each file once. Return counts and digest without exposing any messages."""
    raw = Path(answer).read_bytes()
    rows = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(rows, None) != ["chat_id", "target_price"]:
        raise ValueError("Expected answer header chat_id,target_price")
    predictions = {}
    for i, row in enumerate(rows, 1):
        if len(row) != 2 or not all(cell.strip() for cell in row):
            raise ValueError(f"Expected two nonempty fields at answer record {i}")
        chat_id, price = row
        if chat_id in predictions:
            raise ValueError(f"Duplicate ID at answer record {i}")
        predictions[chat_id] = price
    if len(predictions) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED} answer rows, got {len(predictions)}")

    counts = {name: {"prices": 0, "NONE": 0} for name in VERTICALS}
    with Path(test).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, strict=True)
        if next(reader, None) != ["chat_id", "vertical", "payload"]:
            raise ValueError("Unexpected test schema")
        for i, row in enumerate(reader, 1):
            if len(row) != 3:
                raise ValueError(f"Malformed test record {i}")
            chat_id, vertical, payload = row
            if vertical not in counts:
                raise ValueError(f"Unknown vertical at test record {i}")
            # Removing matched IDs catches both duplicated test IDs and missing predictions.
            if chat_id not in predictions:
                raise ValueError(f"Duplicate or unmatched ID at test record {i}")
            price = predictions.pop(chat_id)
            if price != "NONE":
                messages = json.loads(payload)
                if not isinstance(messages, list) or not any(
                    isinstance(m, dict)
                    and m.get("side") is False
                    and isinstance(m.get("text"), str)
                    and price in m["text"]
                    for m in messages
                ):
                    raise ValueError(f"Price absent from buyer messages at test record {i}")
            counts[vertical]["NONE" if price == "NONE" else "prices"] += 1
    if predictions:
        raise ValueError(f"{len(predictions)} unmatched answer IDs")
    return counts, sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answer", type=Path, nargs="?", default=ROOT / "private" / "answer.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.csv")
    args = parser.parse_args()
    try:
        counts, digest = verify(args.answer, args.test)
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError) as error:
        parser.exit(1, f"Could not read input files ({type(error).__name__})\n")
    except ValueError as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(f"Verified {EXPECTED} unique test IDs")
    for vertical, bucket in counts.items():
        print(f"{vertical}: {bucket['prices']} prices, {bucket['NONE']} NONE")
    print("SHA-256", digest)


if __name__ == "__main__":
    main()
