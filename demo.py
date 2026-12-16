"""Three synthetic checks of the review rules. No training or private inputs."""

from src.reasoning.guard import price, revision


def example(title, dialog, old, proposed, expected, rule):
    result = rule(old, proposed, dialog)
    if result != expected:
        raise ValueError(f"{title} · expected {expected}, got {result}")
    print(
        f"{title}\n{dialog}\nИсходный ответ {old} · Предложенная замена {proposed} · Итог {result}\n"
    )


def realty(old, proposed, dialog):
    return price("Realty", old, proposed, dialog)


if __name__ == "__main__":
    print("B — покупатель, S — продавец. Варианты ответа заданы заранее.\n")
    example(
        "Покупатель повысил ставку",
        "B: За 12000 заберу.\nS: Могу за 14500.\nB: Давайте за 13000 заберу.",
        "13000",
        "12000",
        "13000",
        revision,
    )
    example(
        "Покупатель сам называет цену",
        "B: Могу предложить 35000.\nS: Слишком мало.",
        "35000",
        "NONE",
        "35000",
        realty,
    )
    example(
        "Такую же сумму назвал только продавец",
        "S: Могу предложить 35000.\nB: Подумаю.",
        "35000",
        "NONE",
        "NONE",
        realty,
    )
