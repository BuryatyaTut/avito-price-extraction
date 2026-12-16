"""Require all active rules to agree before changing an answer."""

SERVICE_RULES = ["pitch", "external", "product"]
REALTY_RULES = ["area", "explicit", "install", "unanchored"]
ADDITIONAL_CHECKS = [
    "feasibility",
    "confirmed",
    "parallel_rate",
    "slash",
    "fees_qualified",
    "discount_query",
]


def pick(r, parts):
    changes = {r[n] for n in parts if r[n] != r["base"]}
    assert len(changes) <= 1, (parts, changes)
    return next(iter(changes), r["base"])
