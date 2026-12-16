"""One dialogue per record, no audit labels. Also defines raw-data inference."""

import csv
import json
import re

from src.paths import DATA, GROUPS, WORK, require_hosted
from src.preprocessing.expanded_spans import spans

CATS = {"Goods": "товары", "Realty": "недвижимость", "Services": "услуги", "Transport": "транспорт"}


def encode(row):
    # Replacing placeholders with spaces maintains the original character offsets.
    text = CATS[row["vertical"]]
    options = []
    for turn, m in enumerate(json.loads(row["payload"])):
        raw = m["text"]
        s = re.sub(r"<[A-Z_]+-#\d+>|\\u[0-9a-fA-F]{4}", lambda z: " " * len(z[0]), raw)
        text += "\n" + ("Продавец: " if m["side"] else "Покупатель: ")
        loc = len(text)
        if not m["side"]:
            cand = spans(raw)
            for a, b in cand:
                p = raw[a:b]
                if not p.strip() or p != p.strip():
                    continue
                suffix = s[b : b + 15].lower()
                f = [
                    min(len(p), 16) / 8,
                    min(sum(x.isdigit() for x in p), 8) / 4,
                    bool(re.search("[а-яa-z₽]", p, re.I)),
                    p.endswith("."),
                    a == 0,
                    b == len(s),
                    suffix.lstrip().startswith("?"),
                    any(i <= a and j >= b and (i, j) != (a, b) for i, j in cand),
                    bool(re.match(r"\s*(?:р\b|руб|т\b|млн|тыс|[кk]\b|₽)", suffix)),
                    min(turn, 10) / 10,
                    min(len(s), 120) / 120,
                    not p[0].isdigit(),
                ]
                options.append((loc + a, loc + b, p, list(map(float, f))))
        text += s
    return text, options


def main():
    require_hosted()
    data = DATA
    groups = iter(csv.DictReader(open(GROUPS)))
    with open(WORK / "models/dialogues.jsonl", "w") as f:
        for src in ["train", "val", "test"]:
            with open(data / (src + ".csv"), newline="") as fp:
                for i, r in enumerate(csv.DictReader(fp)):
                    g = next(groups)
                    assert (
                        g["source"] == src and int(g["row"]) == i and g["chat_id"] == r["chat_id"]
                    )
                    if g["part"] == "drop":
                        continue
                    text, options = encode(r)
                    y = r["target"] if g["part"] in ("fit", "val") else None
                    print(
                        json.dumps(
                            [g["part"], i, int(g["fold"]), r["vertical"], y, text, options],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    main()
