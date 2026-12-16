"""Price hypotheses from one message. Offsets always refer to the unmodified text."""

import re
from functools import lru_cache

# Recognize number words by full token, so e.g. «стоимость» isn't «сто».
_WORDS = {}
for value, forms in [
    (0, "ноль нуль"),
    (1, "один одна одну одно одной одного единица единичку"),
    (2, "два две двух пару пара"),
    (3, "три трех"),
    (4, "четыре четырех"),
    (5, "пять пяти"),
    (6, "шесть шести"),
    (7, "семь семи"),
    (8, "восемь восьми"),
    (9, "девять девяти"),
    (10, "десять десяти"),
    (11, "одиннадцать одиннадцати"),
    (12, "двенадцать двенадцати"),
    (13, "тринадцать тринадцати"),
    (14, "четырнадцать четырнадцати"),
    (15, "пятнадцать пятнадцати"),
    (16, "шестнадцать шестнадцати"),
    (17, "семнадцать семнадцати"),
    (18, "восемнадцать восемнадцати"),
    (19, "девятнадцать девятнадцати"),
    (20, "двадцать двадцати"),
    (30, "тридцать тридцати"),
    (40, "сорок сорока"),
    (50, "пятьдесят пятидесяти полтинник полтос пятьсят писят"),
    (60, "шестьдесят шестидесяти"),
    (70, "семьдесят семидесяти"),
    (80, "восемьдесят восьмидесяти"),
    (90, "девяносто девяноста"),
    (100, "сто ста сотня сотню сотку сотка сотен соток"),
    (200, "двести двухсот"),
    (300, "триста трехсот"),
    (400, "четыреста четырехсот"),
    (500, "пятьсот пятисот пятихатка пятихатку"),
    (600, "шестьсот шестисот"),
    (700, "семьсот семисот"),
    (800, "восемьсот восьмисот"),
    (900, "девятьсот девятисот"),
    (1.5, "полтора полторы полутора полторашка полторашку"),
    (150, "полтораста"),
    (500000, "полмиллиона полляма"),
    (10000, "десятка десятку чирик"),
    (5000, "пятерку пятерка пятак"),
    (3000, "трешку трешка"),
    (2000, "двушка двушку"),
]:
    _WORDS.update(dict.fromkeys(forms.split(), value))

_MILLION = (
    r"[кk]{2}|млн?|мил+[иь]он[а-яё]*|мил+ь?|лям[а-яё]*|лимон[а-яё]*|"
    r"мульт(?:а|ов)?|мио|м[. ]л(?:\.н)?|[мmл]"
)
_THOUSAND = (
    r"т[ыи][сщшч][а-яё]*|к[оа]сар[а-яё]*|куск(?:а|ов)?|кусок|тонн[а-яё]*|"
    r"штук[а-яё]*|шт|тыр[а-яё]*|кило|тс?ч|[kктt]"
)
_MONEY = (
    r"руб[а-яё]*|руплей|рэ|р|p|rub|rur|usd|eur|"
    r"бакс[а-яё]*|доллар[а-яё]*|евро|тенге|тг|дирхам[а-яё]*"
)
_END = r"(?![^\W\d_])"
_GAP = r"\s*(?:[.,]\s*)?"
_MAG = re.compile(rf"{_GAP}(?:(?P<m>{_MILLION})|(?P<t>{_THOUSAND}))(?={_END}|[рp]{_END}|руб)", re.I)
_CURRENCY = re.compile(rf"{_GAP}(?:[₽€$₸]|(?:{_MONEY}){_END})", re.I)
_RATE = re.compile(
    r"\s*(?:/\s*|(?:за|в)\s+)(?:месяц|мес|час|сутки|квадрат|куб|человека|м2)\b"
    r"|\s*нал\b|\s*\+\s*(?:ку|коммуналка)\b|\s+с\s+(?:ку|ндс)\b",
    re.I,
)
_HALF = re.compile(r"\s+с\s+половиной\b", re.I)
_TOKEN = re.compile(r"\d+|[^\W\d_]+")
_NUMBER = re.compile(r"\d+(?:(?:\s+|['’.,])\d{3}(?!\d)){0,3}(?:\s*[.,:]\s*\d+)?")
_UNIT_WORD = re.compile(
    r"тыс[а-яё]*|тыщ[а-яё]*|косарь|штуку|лям[а-яё]*|мил+[иь]он[а-яё]*|мил|лимон", re.I
)
_ABBR = re.compile(r"(?:[ктkmtрp]|тыс|руб|млн?|мил|тр|шт)$", re.I)
_JOIN = re.compile(r"\s*(?:за\s+)?", re.I)
_RANGE = re.compile(r"\s*[-–—/]\s*")


def _word(s):
    return _WORDS.get(s.lower().replace("ё", "е"))


def _bases(text):
    """Yield the short and long readings of an ambiguous number."""
    tokens = list(_TOKEN.finditer(text))
    for i, tok in enumerate(tokens):
        start, end = tok.span()
        if tok[0].isdecimal():
            whole = _NUMBER.match(text, start)
            yield start, end
            if whole.end() != end:
                yield start, whole.end()
        elif (value := _word(tok[0])) is not None:
            yield start, end
            for nxt in tokens[i + 1 : i + 3]:
                other = _word(nxt[0])
                if other is None or not text[end : nxt.start()].isspace():
                    break
                if not (100 <= value <= 900 and other < 100 or 20 <= value < 100 and other < 10):
                    break
                value, end = other, nxt.end()
                yield start, end
        elif _UNIT_WORD.fullmatch(tok[0]):
            yield start, end


def spans(text: str) -> list[tuple[int, int]]:
    """Include alternatives because an attached unit may describe something else."""
    result = set()
    by_start = {}
    compounds = []
    for start, end in _bases(text):
        if _UNIT_WORD.fullmatch(text[start:end]):
            compounds.append((start, end))
        if text[start].isdecimal() and _RANGE.match(text, end):
            compounds.append((start, end))
        ends = {end}
        half = _HALF.match(text, end)
        if half:
            ends.add(half.end())
            end = half.end()
        mag = _MAG.match(text, end)
        if mag:
            ends.add(mag.end())
            if mag["m"]:
                compounds.append((start, mag.end()))
        for stop in tuple(ends):
            currency = _CURRENCY.match(text, stop)
            if currency:
                ends.add(currency.end())
        for stop in ends:
            result.add((start, stop))
            rate = _RATE.match(text, stop)
            if rate:
                result.add((start, rate.end()))
            if text.startswith(".", stop) and _ABBR.search(text[start:stop]):
                result.add((start, stop + 1))
    # Join only adjacent amounts, never chains spanning the whole message.
    for start, end in result:
        by_start.setdefault(start, []).append(end)
    for start, end in compounds:
        sep = _RANGE.match(text, end) or _JOIN.match(text, end)
        for stop in by_start.get(sep.end(), ()):
            result.add((start, stop))
    return sorted(result)


@lru_cache(maxsize=16384)
def amount(raw: str) -> float:
    """Approximate the numeric value of a candidate, ignoring exchange rates."""
    raw = raw.strip()
    right = _RANGE.search(raw)
    if right and raw[right.end() : right.end() + 1].isdecimal():
        return amount(raw[right.end() :])
    number = _NUMBER.match(raw)
    if number:
        digits = re.sub(r"[\s'’]", "", number[0])
        parts = re.split("[.,:]", digits)
        if len(parts) > 1 and len(parts[-1]) != 3:
            digits = "".join(parts[:-1]) + "." + parts[-1]
        else:
            digits = "".join(parts)
        value, end = float(digits), number.end()
    else:
        value, end = 0, 0
        for token in _TOKEN.finditer(raw):
            word = _word(token[0])
            if word is None:
                break
            value += word
            end = token.end()
        if not end:
            if not _UNIT_WORD.match(raw):
                return 0.0
            value = 1
    half = _HALF.match(raw, end)
    if half:
        value += 0.5
        end = half.end()
    mag = _MAG.match(raw, end)
    if mag:
        tail = raw[_JOIN.match(raw, mag.end()).end() :]
        extra = amount(tail) if tail and (_NUMBER.match(tail) or _word(tail.split()[0])) else 0
        if mag["m"]:
            value = value * 1_000_000 + (extra * 1000 if extra < 1000 else extra)
        else:
            value = 1000 * (extra or value)
    return float(value)
