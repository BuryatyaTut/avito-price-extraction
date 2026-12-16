"""Resolve price boundaries and revisions using the original speaker order."""

import re

POLICIES = ("high", "span", "revision", "price")


def span(cat, old, high, proposal, confidence, choices, scores):
    """Retain supported unit suffixes. A dot inside a sentence can mark abbreviation."""
    if high == "NONE" or not re.search(r"\d", high):
        return high
    if old.startswith(high) and re.fullmatch(r"\s*(?:к|\+\s*ку)", old[len(high) :], re.I):
        return old
    if confidence == 2 and proposal.startswith(high):
        if re.fullmatch(r"\s*(?:руб|р|₽)", proposal[len(high) :], re.I):
            return proposal
        if (
            cat == "Transport"
            and proposal == high + "."
            and re.search(r"(?:т|тыс|млн)$", high, re.I)
        ):
            return proposal
    for option, score in zip(choices, scores, strict=True):
        if option in (high + "₽", high + " ₽") and score >= 0.4:
            return option
    return high


def revision(old, high, dialog):
    """Hedge overrides when the prior has a later buyer commitment or a hypothetical rival."""
    if high == old or "NONE" in (old, high) or not re.search(r"\d", old):
        return high
    buyer = "\n".join(line[3:] for line in dialog.splitlines() if line.startswith("B: "))

    def last(price):
        return next(
            reversed(list(re.finditer(r"(?<!\d)" + re.escape(price) + r"(?!\d)", buyer, re.I))),
            None,
        )

    earlier, later = last(high), last(old)
    if not earlier or not later:
        return high
    if later.start() > earlier.start():
        if re.match(
            r"[\s,.]*(?:я\s+)?(?:готов[аы]?\s+)?(?:куплю|купить|заберу|возьму)\b",
            buyer[later.end() :].split("\n")[0],
            re.I,
        ):
            return old
    elif later.start() < earlier.start():
        tail = buyer[earlier.end() :].split("\n")[0]
        if re.match(r"\s*(?:забрал|взял|купил)\w*\s+бы\b", tail, re.I):
            return old
    return high


def price(cat, old, high, dialog):
    """Restore a prior when the buyer directly discusses a specific monetary amount."""
    if cat not in ("Transport", "Realty") or high != "NONE" or not re.search(r"\d", old):
        return high
    amount = re.escape(old)
    for line in dialog.splitlines():
        if not line.startswith("B: "):
            continue
        if re.search(
            r"\b(?:цена|цену|могу предложить|за)\s+" + amount + r"\s*(?:[?!.]*$|актуальн\w*\b)",
            line,
            re.I,
        ):
            return old
        if re.search(r"(?<!\d)" + amount + r"\s+окончательная цена\b", line, re.I):
            return old
    return high


def predict(split, base, lookup, votes, tasks):
    rows = base[split]
    result = {name: [r["old"] for r in rows] for name in POLICIES}
    for i, (key, choices, probs) in lookup[split].items():
        row = rows[i]
        if row["cat"] == "Services":
            continue
        vote = votes[key]
        old = row["old"]
        dialog = tasks[key]["dialog"]
        high = choices[vote[0]] if vote[1] == 3 else old
        result["high"][i] = high
        resolved = span(row["cat"], old, high, choices[vote[0]], vote[1], choices, probs["blend"])
        result["span"][i] = resolved
        revised = revision(old, resolved, dialog)
        result["revision"][i] = revised
        result["price"][i] = price(row["cat"], old, revised, dialog)
    return result
