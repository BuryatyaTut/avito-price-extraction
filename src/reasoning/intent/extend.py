"""Exploratory semantic refinements. Work only on previously reviewed cases."""

import re

from src.evaluation.common import N
from src.reasoning.intent.measure import decisions, rules
from src.reasoning.intent.packet import clean


def additional(data, msgs):
    names = [
        "external",
        "pitch",
        "product",
        "feasibility",
        "unanchored",
        "parallel_rate",
        "slash",
        "fees_qualified",
        "discount_query",
    ]
    for r in data:
        p = r["base"]
        r.update(dict.fromkeys(names, p))
        if not r["valid"] or r["conf"] < 2:
            continue
        conv = msgs[r["source"], int(r["index"])]
        text = conv[r["turn"] - 1]["text"]
        high = r["conf"] == 3
        role = r["role"]
        buyers = [clean(m["text"]) for m in conv if not m["side"]]
        if r["vertical"] == "Services":
            if high and r["end"] == "D" and role in ("E", "F", "U"):
                r["external"] = N
            if (
                high
                and role == "U"
                and re.search(
                    r"(?i)прода[юмл]|распрода|вам не нуж|не интересу|предлаг|давайте я|[яю] вам",
                    " ".join(buyers[:2]),
                )
            ):
                r["pitch"] = N
            if (
                role == "F"
                and r["end"] in ("D", "T")
                and re.search("(?i)готов[аыое]", " ".join(buyers))
            ):
                r["product"] = N
            if (
                "?" in text
                and re.search(r"(?i)(?:улож|уклад|вписа)", text)
                and not re.search(
                    r"(?i)бюджет|хотел|планир|рассчитыв|максим|надо|нужно|готов", text
                )
            ):
                r["feasibility"] = N
            continue
        if p == N:
            continue
        if (
            r["decimal"] == N
            and re.fullmatch(r"\d+[,.]\d{1,2}", p)
            and not any(
                re.search(r"\d|цен|прод|сколько|предл|покуп|купл|готов", clean(m["text"]), re.I)
                for m in conv[: r["turn"] - 1]
            )
        ):
            r["unanchored"] = N
        if high and r["rate"] == "T" and role == "D":
            if re.fullmatch(r"\d+", p) and any(
                m["side"] and re.search(r"(?i)\d.{0,14}в месяц\b", m["text"])
                for m in conv[: r["turn"] - 1]
            ):
                r["parallel_rate"] = r["monthly"]
            if re.search(r"(?i)/\s*месяц\b", p):
                r["slash"] = r["monthly"]
            if re.search(r"(?i)(?:тыс[а-я]*|руб[а-я]*|₽|\dк)\s+\+", p):
                r["fees_qualified"] = r["utilities"]
        if (
            role == "D"
            and not high
            and "?" in text
            and re.search(r"(?i)скидк", text)
            and not re.search("(?i)готов|платить|предлага|за |сниму|по цене", text)
        ):
            r["discount_query"] = N
    return names


def table():
    data, msgs = decisions()
    rules(data, msgs)
    names = additional(data, msgs)
    return data, msgs, names
