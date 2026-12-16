"""Price hypotheses from one message. Offsets always refer to the unmodified text."""

# Extended buyer grammar used by the reader, retrieval and service classifier.
import re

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
    r"штук[а-яё]*|шт|тыр[а-яё]*|кило|тс?ч|сот|десят(?:ка|ков)|[kктt]"
)
_MONEY = (
    r"руб[а-яё]*|руплей|рт|рэ|р|p|rub|rur|usd|eur|"
    r"бакс[а-яё]*|доллар[а-яё]*|евро|тенге|тг|дирхам[а-яё]*"
)
_END = r"(?![^\W\d_])"
_GAP = r"\s*(?:[.,]\s*)?"
_MAG = re.compile(rf"{_GAP}(?:(?P<m>{_MILLION})|(?P<t>{_THOUSAND}))(?={_END}|[рp]{_END}|руб)", re.I)
_CURRENCY = re.compile(rf"{_GAP}(?:[₽€$₸]|(?:{_MONEY}){_END})", re.I)
_RATE = re.compile(
    r"\s*(?:/\s*|(?:за|в)\s+)(?:1\s+)?(?:месяц|мес|час|сутки|квадрат|куб|человека|кв\.?\s*м|м[²2])\b"
    r"|\s*(?:\+\s*[-−]|±)|\s+максимум\b|\s*нал\b|\s*\+\s*(?:ку|коммуналка)\b|(?:\s+|\.\s*)с\s+(?:ку|ндс)\b",
    re.I,
)
_HALF = re.compile(r"\s+с\s+половиной\b", re.I)
_TOKEN = re.compile(r"\d+|[^\W\d_]+")
_NUMBER = re.compile(r"\d+(?:(?:\s+|['’.,])\d{3}(?!\d)){0,3}(?:\s*[.,:'’]\s*\d+)?")
_UNIT_WORD = re.compile(
    r"тыс[а-яё]*|тыщ[а-яё]*|косарь|штуку|лям[а-яё]*|мил+[иь]он[а-яё]*|мил|лимон", re.I
)
_ABBR = re.compile(r"(?:[ктkmtрp]|тыс|руб|млн?|мил|тр|шт)$", re.I)
_JOIN = re.compile(r"[\s.]*(?:за\s+)?", re.I)
_RANGE = re.compile(r"\s*[-–—/+]\s*")


# Literal surrogate escapes and numbered anonymisation tags can produce
# several fake amounts each. Skip them without changing any source offsets.
_META = re.compile(r"<[A-Z_]+-#\d+>|\\u[0-9a-fA-F]{4}")
_SUFFIX = re.compile(r"(?:[оo]+|-?ку|ть|\s*лур|\s+кредит(?:ом)?)\b", re.I)
_PREFIX = re.compile(r"\bруб(?:ля|лей|ль)?\s+(?=\d)", re.I)
_FRACTION = re.compile(r"\bпол\s*цены\b", re.I)
_THOUSAND_RUB = re.compile(r"\.\s*т\.?\s*р\b", re.I)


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
                if not (
                    100 <= value <= 900
                    and other < 100
                    or 20 <= value < 100
                    and other < 10
                    or 1 <= value <= 9
                    and 100 <= other <= 900
                ):
                    break
                value, end = other, nxt.end()
                yield start, end
        elif _UNIT_WORD.fullmatch(tok[0]):
            yield start, end


def spans(text: str) -> list[tuple[int, int]]:
    """Include alternatives because an attached unit may describe something else."""
    if "<" in text or "\\u" in text:
        text = _META.sub(lambda m: "_" * len(m[0]), text)
    result = {m.span() for m in _FRACTION.finditer(text)}
    by_start = {}
    compounds = []
    for start, end in _bases(text):
        if _UNIT_WORD.fullmatch(text[start:end]):
            compounds.append((start, end))
        if text[start].isdecimal() and _RANGE.match(text, end):
            compounds.append((start, end))
        ends = {end}
        if text[start].isdecimal():
            suffix = _SUFFIX.match(text, end)
            if suffix:
                ends.add(suffix.end())
            if text.startswith(".", end) and "." in text[start:end]:
                ends.add(end + 1)
        half = _HALF.match(text, end)
        if half:
            ends.add(half.end())
            end = half.end()
        mag = _MAG.match(text, end)
        if mag:
            ends.add(mag.end())
            if mag["m"]:
                compounds.append((start, mag.end()))
                unit = _THOUSAND_RUB.match(text, mag.end())
                if unit:
                    ends.add(unit.end())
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
    for prefix in _PREFIX.finditer(text):
        for stop in by_start.get(prefix.end(), ()):
            result.add((prefix.start(), stop))
    for start, end in compounds:
        sep = _RANGE.match(text, end) or _JOIN.match(text, end)
        for stop in by_start.get(sep.end(), ()):
            result.add((start, stop))
    return sorted(result)
