"""Dense context features for an exact, end-exclusive buyer price span."""

import re


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


# These markers can be attached directly to the digits. Keep a right word
# boundary so e.g. «км» doesn't look like «к» and «раз» doesn't look like «р».
_SCALE = r"(?:тыс(?:яч[аиу]?)?|тыщ[аиу]?|тыр|т\.?\s?р|т|[кk]{1,2}|млн|миллион(?:а|ов)?|лям(?:а|ов)?|млрд|косар(?:ь|я|ей))"
_CASH = (
    r"(?:руб(?:л(?:ь|я|ей)|ас(?:а|ов)?)?|р|rub|доллар(?:а|ов)?|евро|usd|eur|у\.?\s?е)(?!\w)|[₽$€]"
)
_SCALE_IN = _rx(rf"(?<![^\W\d]){_SCALE}(?!\w)")
_CASH_IN = _rx(rf"(?<![^\W\d])(?:{_CASH})")
_NEXT_SCALE = _rx(rf"\s*{_SCALE}(?!\w)")
_NEXT_CASH = _rx(rf"\s*(?:{_CASH})")
_DIGIT = re.compile(r"\d")
_GROUP = re.compile(r"\d\s+\d{3}(?!\d)")
_DECIMAL = re.compile(r"\d[.,]\d")
_LEFT_JOIN = re.compile(r"(\d+)([\s.,:–—/+-]*)$")
_RIGHT_JOIN = re.compile(r"([\s.,:–—/+-]*)(\d+)")
_OTHER_TEXT = _rx(r"[а-яёa-z0-9]")
_PHONE = re.compile(r"(?<!\d)(?:\+?[78][ ()-]*)?\d{3}[ ()-]*\d{3}[ -]*\d{2}[ -]*\d{2}(?!\d)")
_DATE_TIME = re.compile(r"(?<!\d)(?:\d{1,2}:\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})(?!\d)")
_URL = _rx(r"(?:https?://|www\.|avito\.ru/)\S+")
_CLAUSE = re.compile(r"[!?;\n]|[.]\s+|\d")
_RANGE = _rx(r"\d\s*(?:(?:тыс\w*|[кkт]|руб\w*|р)\.?\s*)?(?:до|или|[-–—/])\s*$")

_BUY = r"заб[еи]р\w*|бер[уыёе]\w*|возьм\w*|куп(?:лю|им|ить|ил\w*)|покуп\w*|приед\w*|подъед\w*"
_OFFER = (
    r"предл(?:ож|аг)\w*|да(?:м|дим|ю|вать)|заплачу|готов\w*|могу|можем|соглас\w*|устроит|налич\w*"
)
_ASK = r"отда\w*|отд[аёе]т\w*|продад\w*|прода[её]те|продать|уступ\w*|сдела\w*|рассмотр\w*|можно|пойд[её]т|согласны"
_BUDGET = r"бюджет\w*|макс(?:им\w*)?|потолок|предел\w*|располага\w*|тяну|укладыва\w*|есть|только|всего|не\s+(?:больше|более|выше|дороже)"
_PRICE = r"цен\w*|стоимост\w*|стоит|сколько|ценник\w*|миним\w*|крайн\w*|торг\w*|окончательн\w*"
_DISCOUNT = r"скид\w*|скин\w*|сброс\w*|сниж\w*|дисконт\w*|выч[её]т\w*|дешевле|минус|уступк\w*"
_SHIPPING = r"достав\w*|пересыл\w*|отправ\w*|привез\w*|транспортиров\w*|курьер\w*|почт\w*|сдэк\w*"
_TRADE = r"обмен\w*|меняю|допла\w*|добав\w*|трейд\w*|зач[её]т\w*|разниц\w*"
_NEGATIVE = r"дорог\w*|дороже|много|не|нет|мало|отказ\w*|перебор|дороговато"
_CUES = {
    key: _rx(rf"\b(?:{words})\b")
    for key, words in {
        "buy": _BUY,
        "offer": _OFFER,
        "ask": _ASK,
        "budget": _BUDGET,
        "price": _PRICE,
        "discount": _DISCOUNT,
        "shipping": _SHIPPING,
        "trade": _TRADE,
        "negative": _NEGATIVE,
        "finance": r"залог\w*|аванс\w*|комисси\w*|взнос\w*|предоплат\w*|кредит\w*|рассроч\w*|плат[её]ж\w*",
        "reference": r"нов\w*|покупал\w*|брал\w*|стоят|наш[её]л|видел\w*|магазин\w*|других|раньше|рынк\w*",
        "contact": r"номер\w*|тел\w*|звон\w*|ватс\w*|вотс\w*|адрес\w*|улиц\w*|дом|подъезд\w*",
        "spec": r"пробег\w*|размер\w*|год\w*|модел\w*|памят\w*|айфон\w*|iphone|площад\w*|этаж\w*|объ[её]м\w*",
    }.items()
}
_PREP = {
    key: _rx(rf"\b(?:{words})\s*[:=]?\s*$")
    for key, words in {
        "for": "за",
        "upper": "до|максимум",
        "lower": "от|минимум",
        "per": "по|на",
        "approx": "около|примерно|районе|порядка|где-то",
    }.items()
}
_UNIT = _rx(
    r"\s*[-–]?\s*(?:%|(?:шт\w*|штук\w*|пар[уыа]?|единиц\w*|чел\w*|комнат\w*|этаж\w*|кг|км|мм|см|м[²2]?|метр\w*|сот\w*|л|гб|gb|тб|tb|вт|дюйм\w*|раз\w*|дн\w*|день|час\w*|ч|мин\w*|сут\w*|месяц\w*|лет|год\w*|г|числа|го)(?!\w))"
)
_INTENT = _rx(rf"\b(?:{_BUY}|{_OFFER}|{_ASK}|{_BUDGET}|за|до)\b")
_NEGOTIATION = _rx(rf"\b(?:{_PRICE}|{_DISCOUNT}|{_TRADE}|{_SHIPPING}|{_ASK}|предлаг\w*|дадите)\b")
_REPLY = _rx(
    r"\b(?:да|нет|нету|ок|хорошо|ладно|давайте|соглас\w*|мало|дешево|отдам|уступ\w*|готов\w*|забира\w*|не\s+могу|минимум|ниже|торг\w*)\b"
)


def features(messages: list[dict], i: int, start: int, end: int, vertical: str) -> dict[str, float]:
    """Use original offsets throughout, including for spans inside a number."""
    text = messages[i]["text"]
    before, span, after = text[:start], text[start:end], text[end:]
    left, right = before[-64:], after[:64]
    a, b = _LEFT_JOIN.search(left), _RIGHT_JOIN.match(right)
    prev = messages[i - 1] if i else None
    nxt = messages[i + 1] if i + 1 < len(messages) else None
    prev_text = (prev or {}).get("text") or ""
    next_text = (nxt or {}).get("text") or ""
    digits = _DIGIT.findall(span)
    f = {
        "span_len": len(span),
        "digits": len(digits),
        "spaces": sum(c.isspace() for c in span),
        "grouped": bool(_GROUP.search(span)),
        "decimal": bool(_DECIMAL.search(span)),
        "scale": bool(_SCALE_IN.search(span)),
        "cash": bool(_CASH_IN.search(span)),
        "dot_end": span.endswith("."),
        "caps": any(c.isupper() for c in span),
        "leading_zero": digits[:1] == ["0"],
        "ends_digit": span[-1:].isdigit(),
        "miss_scale": bool(_NEXT_SCALE.match(right)),
        "miss_cash": bool(_NEXT_CASH.match(right)),
        "unit": bool(_UNIT.match(right)),
        "plus": left.rstrip().endswith("+"),
        "minus": left.rstrip().endswith(("-", "−")),
        "range_high": bool(_RANGE.search(left)),
        "question": right.lstrip().startswith("?"),
        "has_question": "?" in text,
        "alone": not (_OTHER_TEXT.search(before) or _OTHER_TEXT.search(after)),
        "before": len(before),
        "after": len(after),
        "msg_len": len(text),
        "digit_before": bool(_DIGIT.search(before)),
        "digit_after": bool(_DIGIT.search(after)),
        "messages": len(messages),
        "index": i,
        "remaining": len(messages) - i - 1,
        "prev_seller": bool(prev and prev["side"]),
        "next_seller": bool(nxt and nxt["side"]),
        "prev_number": bool(_DIGIT.search(prev_text)),
        "next_number": bool(_DIGIT.search(next_text)),
        "prev_negotiation": bool(_NEGOTIATION.search(prev_text)),
        "prev_intent": bool(_INTENT.search(prev_text)),
        "next_intent": bool(_INTENT.search(next_text)),
        "response": bool(_REPLY.search(next_text)),
    }
    for key, pattern in (("phone", _PHONE), ("date_time", _DATE_TIME), ("url", _URL)):
        f[key] = any(m.start() < end and start < m.end() for m in pattern.finditer(text))

    for side, neighbor, join, edge in (
        ("left", left[-1:], a, span[:1]),
        ("right", right[:1], b, span[-1:]),
    ):
        sep = join[2 if side == "left" else 1] if join else None
        f[side + "_letter"] = neighbor.isalpha()
        f[side + "_digit"] = neighbor.isdigit()
        f[side + "_group"] = bool(edge.isdigit() and sep and sep.isspace())
        f[side + "_decimal"] = edge.isdigit() and sep in (".", ",")
        f[side + "_dash"] = sep in ("-", "–", "—", "/")

    # Limit cue scope to the current clause and avoid leaking intent from
    # another amount, e.g. «доставка 500, за 7000 заберу».
    left = _CLAUSE.split(left)[-1]
    right = _CLAUSE.split(right, maxsplit=1)[0]
    for key, pattern in _PREP.items():
        f[key] = bool(pattern.search(left))
    for key, pattern in _CUES.items():
        # Higher means nearer. Zero denotes no occurrence on that side.
        f[key + "_before"] = max(
            (65 - len(left) + m.end() for m in pattern.finditer(left)), default=0
        )
        match = pattern.search(right)
        f[key + "_after"] = 65 - match.start() if match else 0
    for category in ("goods", "transport", "realty", "services"):
        f[category] = vertical.lower() == category
    return {"ctx_" + key: float(value) for key, value in f.items()}
