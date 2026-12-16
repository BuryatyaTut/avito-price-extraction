"""Services-weighted candidate classifier. Use the baseline features for the same split."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.paths import require_hosted
from src.preprocessing import pipeline
from src.preprocessing import price_spans as spans


def cue(body):
    return re.compile(rf"\b(?:{body})\b")


# Distinguish paying for a service from checking the provider's advertised rate
# or naming an amount that the customer wants to receive.
PAY = cue(
    r"платить|плачу|заплачу|оплачу|отдать|выделить|дать|предлагаю|рассчитывал\w*|рассчитыва\w*|потян\w*|готов\w*|могу|можем"
)
SELL = cue(
    r"продам|продать|сдать|продаю|выкуп\w*|купите|скуп\w*|заберете|возьмете|получить|хочу\s+за|отдам|сдаю"
)
REQUEST = cue(
    r"сможете|сдела\w*|возьметесь|приедете|поможете|окажете|выполни\w*|получится|улож\w*|согласны|поедете|отвезете|договор\w*"
)
ASK = cue(
    r"сколько|почем|какая\s+цен\w*|уточни\w*|подскаж\w*|стоить|стоит|обойдется|цену\s+скаж\w*|от\s+чего"
)
AD = cue(
    r"у\s+вас|объявлени\w*|в\s+описании|актуальн\w*|написан\w*|указан\w*|прайс\w*|сайт\w*|в\s+профиле|цен[аеы]\s+за"
)
CALC = cue(
    r"итого|выйдет|выходит|получается|суммарно|расчет\w*|рассчита\w*|посчита\w*|считать|вместе\s+с"
)
BUDGET = cue(
    r"бюдж\w*|на\s+руках|по\s+деньгам|располага\w*|могу\s+позволить|есть\s+только|в\s+наличии|осталось|накопил\w*"
)
FORM = cue(
    r"услуг\w*|заявк\w*|задач\w*|комментари\w*|заказ\w*|пожелани\w*|обсудим|подходит|подробности"
)
LIMIT = cue(
    r"максим\w*|предел\w*|потолок|край|не\s+(?:более|дороже|больше|выше)|хотелось\s+бы|до|в\s+районе|около"
)
TOTAL = cue(
    r"под\s+ключ|за\s+(?:все|работу|заказ|объем|услугу)|вся\s+работа|целиком|общая\s+сумма|с\s+материал\w*"
)
REFERENCE = cue(
    r"предлагали|предложили|раньше|мне\s+сказали|в\s+другом|другие|нашел|нашла|сделали|платил\w*|покупал\w*"
)
REPLY_BUY = cue(r"куплю|заберу|возьму|выкуп\w*|скуп\w*|покупа\w*|предложить|оцен\w*|продаете")
REPLY_COST = cue(
    r"стоить|стоимост\w*|обойдется|будет|по\s+цене|цена|тариф\w*|рассчита\w*|выезд|работа|сделаем|сделаю"
)
REPLY_REFUSE = cue(
    r"к\s+сожалению|увы|не\s+(?:смогу|могу|получится|работаю|хватит)|маловато|мало|дешев\w*|дороже|миним\w*|нереально|ниже"
)
PROMPT = cue(
    r"бюдж\w*|предлага\w*|цену\s+назовите|сумм\w*|сколько\s+готов\w*|рассчитыва\w*|по\s+деньгам"
)
RATE = re.compile(
    r"^\s*(?:/|(?:за|в|на|с)\s+)(?:\d+\s*)?(?:ч\b|час\w*|мин\w*|день|сут\w*|месяц\w*|мес|смен\w*|чел\w*|шт\w*|м[²2]?|метр\w*|кв\w*|км|кг|тонн\w*|заняти\w*|урок\w*|рейс\w*|точк\w*)\b"
)
COUNT = re.compile(
    r"^\s*[- ]?\s*(?:[xх×*]\s*\d|(?:чел\w*|мест\w*|м[²³23]?|метр\w*|см|мм|кв\w*|шт\w*|час\w*|мин\w*|дн\w*|сут\w*|км|кг|тонн\w*|комнат\w*|этаж\w*|точк\w*|поезд\w*|рейс\w*|раз\w*|лет|год\w*)\b)"
)
OPERATOR = re.compile(r"\d\s*[xх×*+=]\s*\d")
BREAK = re.compile(r"[!?;\n\d]|\.\s+")
PREFIX = re.compile(r"\b(по|на|за|до|от)\s*[:=—-]?\s*$")
FIGURES = re.compile(r"\d{2,}")
TAGS = re.compile(r"<[A-Z_]+\d*>")


def clean(text):
    return TAGS.sub(lambda m: " " * len(m[0]), text).lower().replace("ё", "е")


def features(text, start, end, prev="", reply=""):
    """Inputs here are cleaned without changing offsets. Keep cues local to the figure."""
    left, right = text[:start], text[end:]
    lead = BREAK.split(left[-90:])[-1]
    tail = BREAK.split(right[:90], maxsplit=1)[0]
    local = lead + " " + tail
    prep = PREFIX.search(lead)
    budget = BUDGET.search(lead)
    return (
        bool(budget),
        bool(budget and FORM.search(text)),
        bool(LIMIT.search(lead)),
        bool(PAY.search(local)),
        bool(SELL.search(local)),
        bool(REQUEST.search(local)),
        bool(ASK.search(text)),
        bool(AD.search(local)),
        bool(CALC.search(local)),
        bool(TOTAL.search(local)),
        bool(REFERENCE.search(local)),
        bool(RATE.match(right)),
        bool(COUNT.match(right)),
        bool(OPERATOR.search(text)),
        bool(REPLY_BUY.search(reply)),
        bool(REPLY_COST.search(reply)),
        bool(REPLY_REFUSE.search(reply)),
        bool(PROMPT.search(prev)),
        bool(REPLY_COST.search(prev)),
        bool(ASK.search(local) and "?" in text),
        len(FIGURES.findall(left)),
        len(FIGURES.findall(right)),
        *(bool(prep and prep[1] == word) for word in ("по", "на", "за", "до", "от")),
    )


def extract(split):
    """Return one row per pipeline candidate, in source order for fold slicing."""
    if split not in ("train", "val", "test"):
        raise ValueError("Invalid split")
    source = pipeline.ROOT / "data" / f"{split}.csv"
    digest = hashlib.sha256()
    for path in (source, Path(__file__), Path(spans.__file__), Path(pipeline.__file__)):
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    path = pipeline.ROOT / ".cache" / f"services_features_{split}_{digest.hexdigest()[:20]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return data["X"]
    rows = []
    with source.open(encoding="utf-8-sig", newline="") as src:
        for record in csv.DictReader(src):
            chat = json.loads(record["payload"])
            texts = [clean(m["text"]) for m in chat]
            prev = ""
            for i, m in enumerate(chat):
                if m["side"]:
                    prev = texts[i]
                    continue
                candidates = spans.spans(m["text"])
                if candidates:
                    reply = " ".join(
                        texts[k] for k in range(i + 1, min(i + 4, len(chat))) if chat[k]["side"]
                    )
                    rows.extend(features(texts[i], a, b, prev, reply) for a, b in candidates)
    X = np.asarray(rows, dtype=np.float32)
    from src.training.baseline import checkpoint

    checkpoint(path, dict(X=X))
    return X


def design(ds, extra, lexical):
    """Row-relative lexical evidence is fold-safe because a chat stays in one fold."""
    if len(extra) != len(ds.y) or lexical.shape != ds.y.shape or not np.isfinite(lexical).all():
        raise ValueError("Missing or misaligned candidate scores")
    maxima = np.zeros(len(ds.ids))
    np.maximum.at(maxima, ds.groups, lexical)
    gap = maxima[ds.groups] - lexical
    return np.column_stack((ds.X, extra, lexical, gap, gap == 0)).astype(np.float32)


def fit_predict(a, b, xa, xb, base):
    """Fit on Dataset a with fold-local OOF scores and predict Dataset b."""
    oof = 0.7 * base["oof_sparse"] + 0.3 * base["oof_alt"]
    lex = 0.7 * base["sparse"] + 0.3 * base["alt"]
    X = design(a, xa, oof)
    X_eval = design(b, xb, lex)
    service_rows = np.asarray(a.verticals)[a.groups] == "Services"
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.075,
        max_leaf_nodes=19,
        min_samples_leaf=18,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=37,
    )
    model.fit(X, a.y, sample_weight=np.where(service_rows, 3.0, 1.0))
    return model.predict_proba(X_eval)[:, 1]


def run(final):
    require_hosted()
    from src.training import baseline as train

    split = "test" if final else "val"
    cache = pipeline.ROOT / ".cache"
    signature = train.fingerprint(final)
    ds, dest = pipeline.load("train"), pipeline.load(split)
    extra = extract("train")
    if final:
        ds = train.combine(ds, pipeline.load("val"))
        extra = np.vstack((extra, extract("val")))
    with np.load(cache / f"{split}.npz", allow_pickle=False) as scores:
        if not scores["complete"] or scores["fingerprint"] != signature:
            raise ValueError(
                "Run src.training.baseline for this split before fitting the Services classifier"
            )
        stacked = scores["stacked"]
        prob = fit_predict(ds, dest, extra, extract(split), scores)
    train.checkpoint(cache / f"services_{split}.npz", dict(services=prob, fingerprint=signature))
    if not final:
        for name, scores in (
            ("base", stacked),
            ("services", prob),
            ("blend", 0.5 * (prob + stacked)),
        ):
            train.report(dest, name, train.predict(dest, scores, 0.4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Fit train+val and score test")
    run(parser.parse_args().final)
