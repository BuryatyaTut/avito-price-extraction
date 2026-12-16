"""Validate each cited buyer message before applying the intent rules."""

import json
import re

from src.evaluation.common import N, read
from src.paths import INTENT
from src.reasoning.intent.packet import base, messages


def decisions():
    data = base()
    msgs = messages(data)
    lookup = {(r["split"], int(r["row"])): r for r in data}
    assert len(lookup) == len(data)
    for r in data:
        r.update(role="", style="", end="", turn="", n="", conf="", price="", rate="", valid=False)
    for cat, ballot in [("Services", "svc"), ("Realty", "rent")]:
        mapping = json.loads((INTENT / (cat + ".json")).read_text())
        lines = (INTENT / (cat + ".txt")).read_text().splitlines()
        bad = []
        for i, ((dest, p), v, line) in enumerate(
            zip(mapping, read(INTENT / f"{ballot}.csv"), lines, strict=True)
        ):
            assert int(v["n"]) == i == int(line.split()[0]), (i, v)
            assert v["confidence"] in ("1", "2", "3")
            t = int(v["turn"])
            if ballot == "svc":
                assert (
                    v["role"] in set("RUFEPQO")
                    and v["end"] in set("DTNCAW")
                    and v["style"] in set("SBM")
                )
            else:
                assert v["role"] in set("DACLFU") and v["rate"] in set("TYX")
            q = v.get("price", p)
            for s, j in dest:
                r = lookup[s, j]
                assert r["base"] == p and r["vertical"] == cat and r["n"] == ""
                conv = msgs[r["source"], int(r["index"])]
                ok = (
                    q != N
                    and 0 < t <= len(conv)
                    and not conv[t - 1]["side"]
                    and q in conv[t - 1]["text"]
                )
                if not ok and q != N:
                    bad.append(i)
                r.update(
                    role=v["role"],
                    end=v.get("end", ""),
                    style=v.get("style", ""),
                    price=q,
                    rate=v.get("rate", ""),
                    turn=t,
                    n=i,
                    conf=int(v["confidence"]),
                    valid=ok,
                )
        if bad:
            print(cat, "ignored invalid review citations:", len(set(bad)))
    return data, msgs


def rules(data, msgs):
    names = [
        "closed",
        "ended",
        "prompted",
        "confirmed",
        "area",
        "decimal",
        "explicit",
        "install",
        "monthly",
        "review_rate",
        "utilities",
    ]
    for r in data:
        p = r["base"]
        r.update(dict.fromkeys(names, p))
        cat = r["vertical"]
        if cat not in ("Services", "Realty"):
            continue
        conv = msgs[r["source"], int(r["index"])]
        role = r["role"]
        good = r["valid"] and r["conf"] == 3
        if cat == "Services":
            if good:
                if r["end"] == "D" and role in ("R", "U", "F", "E"):
                    r["closed"] = N
                if r["closed"] == N or role == "U" or (role == "F" and r["end"] == "T"):
                    r["ended"] = N
                if role == "R" and r["style"] == "S" and r["end"] in ("N", "C"):
                    r["prompted"] = N
            if p == N:
                continue
            # A confirmation requires an affirmative seller answer and two prior price proposals.
            seen = False
            for j, m in enumerate(conv[:-1]):
                if m["side"]:
                    continue
                if p in m["text"]:
                    seen = True
                if not seen or not re.search(r"(?i)край|последн|миним|окончател", m["text"]):
                    continue
                digits = re.findall(r"(?<!\d)\d{2,}(?!\d)", m["text"])
                if len(digits) != 1 or not p.isdigit() or int(digits[0]) <= int(p):
                    continue
                if not conv[j + 1]["side"] or not re.search(
                    r"(?i)^\s*(да|верно|точно|ага)\b", conv[j + 1]["text"]
                ):
                    continue
                prior = [
                    t["text"]
                    for t in conv[:j]
                    if not t["side"]
                    and re.search(r"(?i)за |отдад|забер|купл|готов|приех", t["text"])
                ]
                if len(prior) >= 2:
                    r["confirmed"] = digits[0]
            continue
        if not good:
            continue
        text = conv[r["turn"] - 1]["text"]
        q = r["price"]
        if p == N:
            if role in ("D", "A") and re.search(
                r"(?i)\b(?:готов[аы]?|дам|дадим|предлагаю|заплачу|заплатим|сниму|снимем|оплачу|бюджет|потяну|плачу|платить|давайте)\b",
                text,
            ):
                if role == "D":
                    r["explicit"] = q
                if role == "A":
                    r["install"] = q
            continue
        if role == "C" and any(
            re.search(r"(?i)площад|квадрат|кв\b|м²|метр|взнос|платеж|платёж", m["text"])
            for m in conv
        ):
            r["area"] = N
        if role == "L" and re.fullmatch(r"\d+[,.]\d+", p):
            r["decimal"] = N
        if role == "D" and re.sub(r"\D", "", p) == re.sub(r"\D", "", q):
            r["review_rate"] = q
            if r["rate"] == "T":
                # Include prepositional duration on a bare number. A currency-marked amount
                # is already complete and a slash begins a separate rate denominator.
                m = re.search(r"(?<!\d)(" + re.escape(p) + r"\s+в\s+месяц)\b", text, re.I)
                if p.isdigit() and m:
                    r["monthly"] = m[1]
                if re.search(r"(?i)руб|₽|тыс|\dк\b", p):
                    r["monthly"] = re.sub(r"(?i)\s*/\s*мес(?:яц)?\.?$", "", p)
            r["utilities"] = re.sub(r"(?i)\s*\+\s*(?:к\.?\s*у\.?|коммунал\w*)$", "", p).strip() or p
    return names
