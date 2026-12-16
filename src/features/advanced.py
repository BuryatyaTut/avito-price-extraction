"""Category-independent negotiation cues, with one-message-group history caching."""

import re
from functools import lru_cache


def _words(body):
    return re.compile(rf"\b(?:{body})\b")


# Remove redaction indices while preserving all candidate offsets.
_TAG = re.compile(r"<[A-Z_]+(?:\d+)?>|https?://\S+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?(?:\s+\d{3}\b)*")
_CUT = re.compile(r"[!?;\n]|[.]\s+|\d")
_PUNCT = re.compile(r"[^а-яa-z0-9]+")
_BUDGET = _words(
    r"бюдж\w*|располага\w*|рассчитыва\w*|рассчит\w*|ориентир\w*|"
    r"на\s+руках|у\s+(?:меня|нас)\s+(?:только|есть)|есть\s+(?:всего|только)|"
    r"по\s+деньгам|по\s+финансам|вписа\w*|улож\w*|укладыва\w*|выдел\w*|могу\s+себе"
)
_LIMIT = _words(
    r"макс(?:им\w*)?|потолок|лимит\w*|предел\w*|край|"
    r"не\s+(?:более|больше|выше|дороже|свыше)|(?:больше|выше)\s+не|"
    r"не\s+(?:потяну|смогу)|не\s+хотел\w*\s+бы\s+больше"
)
_APPROX = _words(
    r"примерн\w*|приблизительн\w*|около|районе|порядка|где\s+то|"
    r"в\s+среднем|ориентировочно|плюс\s+минус|округл\w*|желательно"
)
_WILLING = _words(
    r"готов\w*|могу|можем|даю|дам|дадим|предлаг\w*|предлож\w*|"
    r"соглас\w*|устрои\w*|подой\w*|подход\w*|потян\w*|позвол\w*|"
    r"опла\w*|запла\w*|забер\w*|возьм\w*|беру|куплю|сним\w*|"
    r"арендую|закаж\w*|заказал\w*|наня\w*|плачу|дать|отдать|платить"
)
_DEAL = _words(
    r"договор\w*|сойдет\w*|пойдет\w*|уступ\w*|сделае\w*|"
    r"получится|возможно|реально|согласны|отдад\w*|продад\w*|"
    r"рассмотр\w*|давайте|давай|сможете|возьметесь|сдадите|можно\s+ли"
)
_INQUIRY = _words(
    r"сколько|почем|какая\s+цен\w*|как\w*\s+стоимост\w*|"
    r"стоить|обойдется|стоит|актуальн\w*|цена\s+(?:за|указана|верн\w*)|"
    r"подскажите|рассчита\w*|посчита\w*"
)
_OTHER = _words(
    r"нашел|нашла|видел\w*|встречал\w*|раньше|брал\w*|покупал\w*|"
    r"мне\s+(?:уже\s+)?(?:предлаг\w*|предлож\w*|сказали|насчитали)|"
    r"магазин\w*|рынке|на\s+сайте|в\s+объявлении|у\s+других|"
    r"продают|продавал\w*|стоила?|указан\w*|написан\w*"
)
_PER = re.compile(
    r"^\s*(?:/|(?:за|в|на|с)\s+)(?:месяц|мес|час|сутки|день|ночь|недел\w*|смен\w*|работ\w*|все|шт\w*|чел\w*|кв\w*|метр\w*|м2)\b"
)
_QUANTITY = re.compile(
    r"^\s*[- ]?\s*(?:%|(?:[хx×*]\s*\d)|(?:шт\w*|человек\w*|гост\w*|"
    r"взросл\w*|дет\w*|ребен\w*|комн\w*|кв\w*|эт\w*|сот\w*|метр\w*|"
    r"м[²³23]?|см|мм|км|кг|тонн\w*|час\w*|мин\w*|дн\w*|сут\w*|"
    r"ноч\w*|месяц\w*|год\w*|раза?|числа|поезд\w*|мест\w*)\b)"
)
_DIM = re.compile(r"\d\s*[xх×*]\s*$")
_TEMPLATE = _words(
    r"пользователь|автоматически|автоответ\w*|оставил\w*\s+заявк\w*|"
    r"отправил\w*\s+(?:заявк\w*|запрос\w*)|связаться\s+со\s+мной|"
    r"параметры|описание\s+задачи|тип\s+услуги|заявка\s+на"
)
_PROMPT = _words(
    r"бюдж\w*|рассчитыва\w*|предлагайте|предложите|предлагаете|дадите|"
    r"за\s+сколько|какую\s+(?:цену|сумму)|сколько\s+(?:готов\w*|даете|можете)|"
    r"ваш\w*\s+(?:цен\w*|вариант\w*|предложени\w*)"
)
_REFUSE = _words(
    r"нет|неа|мало|низк\w*|дешев\w*|невозможн\w*|смешн\w*|"
    r"не\s+(?:готов\w*|могу|смогу|продам|отдам|интерес\w*|устраива\w*|получится|подойдет)|"
    r"без\s+торга|цена\s+окончательн\w*"
)
_COUNTER = _words(
    r"миним\w*|край\w*|последн\w*|ниже|торг\w*|скин\w*|уступ\w*|"
    r"отдам|продам|хотя\s+бы|добав\w*|дороже|за\s+так\w*|от\s+\d+"
)
_DETAILS = _words(
    r"уточни\w*|како\w*|какие|какая|когда|где|куда|откуда|адрес\w*|"
    r"размер\w*|площад\w*|дат\w*|фото\w*|пришли\w*|сколько\s+человек"
)
_ACCEPT = _words(
    r"хорошо|договорились|ладно|соглас\w*|забирайте|приезжайте|устраивает|подойдет|давайте"
)
_MONEY = r"(?:ты[сщ]\w*|млн|миллион\w*|руб\w*|[ктkpр]|₽)"
_LINK = r"(?:[-—–−/]+|до|или|по)"
_RANGE_DIGITS = re.compile(r"[\d .,]+$")
_PRE_RANGE = re.compile(rf"\d\s*(?:{_MONEY}[.]?\s*)?{_LINK}\s*$")
_POST_RANGE = re.compile(rf"^\s*(?:{_MONEY}[.]?\s*)?{_LINK}\s*\d")
_WHOLE_RANGE = re.compile(rf"\d\s*{_LINK}\s*\d")
_UPPER = re.compile(
    r"(?:^| )(?:до|максимум|макс|край|в пределах|не более|не выше|не дороже|не больше)$"
)
_FOR = re.compile(r"(?:^| )(?:за|по|готов за|можно за)$")


def _clean(text):
    return _TAG.sub(lambda m: " " * len(m[0]), text).lower().replace("ё", "е")


@lru_cache(maxsize=1)
def _history(chat, i):
    # Subsequent candidates in the same message share the same dialogue turns.
    prior, following = chat[:i], chat[i + 1 :]
    sellers = [_clean(t) for seller, t in prior if seller]
    replies = [_clean(t) for seller, t in following if seller][:2]
    buyers = [_clean(t) for seller, t in prior if not seller]
    prompt = " ".join(sellers[-2:])
    reply = " ".join(replies)
    tail = " ".join(buyers[-2:])
    return {
        "seller_prompt": bool(_PROMPT.search(prompt)),
        "reply_refuse": bool(_REFUSE.search(reply)),
        "reply_counter": bool(_COUNTER.search(reply)),
        "reply_accept": bool(_ACCEPT.search(reply)),
        "reply_details": bool(_DETAILS.search(reply)),
        "reply_figure": bool(_NUMBER.search(reply)),
        "prior_bids": sum(
            bool(_NUMBER.search(t) and (_WILLING.search(t) or _DEAL.search(t))) for t in buyers
        ),
        "prior_limits": bool(_LIMIT.search(tail) or _BUDGET.search(tail)),
        "prior_counter": bool(_REFUSE.search(prompt) or _COUNTER.search(prompt)),
        "prior_numbers": sum(bool(_NUMBER.search(t)) for t in buyers),
    }


def extra(messages, i, start, end, vertical) -> dict[str, float]:
    """Recover cues beyond candidate boundaries, including across split turns."""
    chat = tuple((m["side"], m["text"]) for m in messages)
    f = _history(chat, i).copy()
    text = _clean(chat[i][1])
    before, raw, after = text[:start], text[start:end], text[end:]
    left, right = before[-100:], after[:100]
    upper = _PRE_RANGE.search(left)
    lower = _POST_RANGE.search(right)
    # A range's upper bound inherits the opening budget or buy phrase.
    lead = left[: upper.start()] if upper else left
    if upper:
        lead = _RANGE_DIGITS.sub("", lead)
    prior = _CUT.split(lead)[-1]
    post = _CUT.split(right, maxsplit=1)[0]
    if i and not chat[i - 1][0] and not prior.strip():
        prior = _CUT.split(_clean(chat[i - 1][1])[-80:])[-1]
    if i + 1 < len(chat) and not chat[i + 1][0] and not post.strip():
        post = _CUT.split(_clean(chat[i + 1][1])[:80], maxsplit=1)[0]
    prefix = _PUNCT.sub(" ", prior).strip()
    suffix = _PUNCT.sub(" ", post).strip()
    local = prefix + " " + suffix
    f.update(
        {
            "budget": bool(_BUDGET.search(local)),
            "limit": bool(_LIMIT.search(local)),
            "approx": bool(_APPROX.search(local)) or "±" in prior or "+-" in prior,
            "ceiling": bool(_UPPER.search(prefix)),
            "for": bool(_FOR.search(prefix)),
            "willing_before": bool(_WILLING.search(prefix)),
            "willing_after": bool(_WILLING.search(suffix)),
            "deal": bool(_DEAL.search(local)),
            "inquiry": bool(_INQUIRY.search(local)),
            "other_price": bool(_OTHER.search(local)),
            "range_second": bool(upper),
            "range_first": bool(lower),
            "range_whole": bool(_WHOLE_RANGE.search(raw)),
            "quantity": bool(_QUANTITY.match(right) or _DIM.search(left)),
            "per": bool(_PER.match(right)),
            "template": bool(_TEMPLATE.search(text)) or text.count(":") >= 3,
            "placeholder": not raw.strip(),
            "numbers_before": len(_NUMBER.findall(before)),
            "numbers_after": len(_NUMBER.findall(after)),
            "clean_left": len(before.strip()),
            "clean_right": len(after.strip()),
        }
    )
    return {"adv_" + key: float(value) for key, value in f.items()}
