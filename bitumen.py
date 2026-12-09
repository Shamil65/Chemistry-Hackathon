"""Обучение и прогноз свойств битума. Примеры команд в MODEL.md."""
import argparse
import csv
import json
import math
from decimal import Decimal, ROUND_HALF_UP
import re
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


ALIASES = {
    "пылевидный кокс": "коксовая пыль",
    "мелкодисперсный кокс": "коксовая пыль",
    **{f"экстракт селективной очистики {n} масляной фракции": f"экстракт {n}"
       for n in (3, 4)},
}
AVAILABLE = {"ПЛК-нк", "ПЭВД", "ПЭНД-в", "ПП-в", "ЭВА",
             "индустриальное масло И-40", "экстракт 3", "экстракт 4",
             "коксовая пыль", "элементарная сера"}
METHOD = "метод: "


def mass(text):
    return float(text.replace(",", "."))


def parse_recipe(text):
    """Первая доля — основа, последующие — добавки или составные смеси."""
    components = {}
    amounts = []
    for index, term in enumerate(text.split("+")):
        match = re.fullmatch(r"\s*(\d+(?:[,.]\d+)?)\s*%\s*(?:масс\s*)?(.+?)\s*", term)
        if not match:
            raise ValueError(f"Нераспознанная запись: {term}")
        dose = mass(match[1])
        name = " ".join(match[2].split())
        if dose <= 0:
            raise ValueError("Укажите только присутствующие компоненты с положительной дозой")
        amounts.append(dose)
        if index == 0:
            if not re.fullmatch(r"Б\d+|битум", name):
                raise ValueError("Первой укажите массовую долю битума")
            base = name
            continue
        if ":" in name:
            # В строке 227 открывающая скобка пропущена в исходнике.
            blend = re.fullmatch(r"(композит|сухая смесь|сероуглеродный модификатор)\s*\(?(.+?)\)?", name)
            if not blend:
                raise ValueError(name)
            parts = [re.fullmatch(r"\s*([\d.,]+)\s+(.+?)\s*", s) for s in blend[2].split(":")]
            if not all(parts):
                raise ValueError(name)
            total = sum(mass(p[1]) for p in parts)
            ingredients = [(p[2], dose * mass(p[1]) / total) for p in parts]
            ingredients.append((METHOD + blend[1], dose))
        else:
            ingredients = [(name, dose)]
        for material, weight in ingredients:
            key = ALIASES.get(material, material)
            components[key] = components.get(key, 0.0) + weight
    if abs(sum(amounts) - 100) > 0.01:
        raise ValueError(f"Сумма массовых долей {sum(amounts):g}%")
    return base, components


def samples(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [(i, r) for i, r in enumerate(workbook.active.values, 1) if i > 1 and r[0]]
    finally:
        workbook.close()
    bases = {re.search(r"\((Б\d+)\)", r[0])[1]: r[1:3] for _, r in rows if r[0].startswith("БНД")}
    result, seen = [], set()
    for i, r in rows:
        if r[0].startswith("БНД"):
            continue
        base, features = parse_recipe(r[0])
        key = (base, tuple(sorted(features.items())), *r[1:3])
        if key in seen:
            continue
        seen.add(key)
        p = np.nan if r[1] in (None, "300+") else float(r[1])
        t = np.nan if r[2] is None else float(r[2])
        result.append((i, base, features, bases[base], (p, t)))
    return result


def fit(x, delta):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + 10 * np.eye(x.shape[1]), z.T @ (delta - delta.mean()))
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=coef.tolist(), intercept=float(delta.mean()))


def correction(model, x):
    return (x - model["mean"]) / model["scale"] @ model["coef"] + model["intercept"]


def pi(p, t):
    """ИП по разделу 5 ГОСТ 33134-2014, с поправкой ИУС 4-2021."""
    if not (math.isfinite(p) and math.isfinite(t)) or p <= 0 or t == 25:
        return None
    step = Decimal("0.0001")
    logp = Decimal(str(p)).log10().quantize(step, rounding=ROUND_HALF_UP)
    a = ((Decimal("2.9031") - logp) / (Decimal(str(t)) - 25)).quantize(
        step, rounding=ROUND_HALF_UP
    )
    denominator = 1 + 50 * a
    if denominator == 0:
        return None
    index = (30 / denominator - 10).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return float(index) if index else 0.0


def train_view(rows, name, writer):
    names = sorted(set().union(*(r[2] for r in rows)))
    x = np.array([[*r[3], *(r[2].get(k, 0) for k in names)] for r in rows], dtype=float)
    groups = np.array([r[1] for r in rows])
    models, summary, predictions = [], {}, []
    y = np.array([r[4] for r in rows])
    for j, target in enumerate(("P25", "KiSh")):
        valid = np.isfinite(y[:, j])
        pred = np.empty(len(rows))
        for group in np.unique(groups):
            train = valid & (groups != group)
            test = groups == group
            model = fit(x[train], y[train, j] - x[train, j])
            pred[test] = x[test, j] + correction(model, x[test])
        summary[target] = {
            "n": int(valid.sum()),
            "baseline_MAE": float(np.abs(x[valid, j] - y[valid, j]).mean()),
            "ridge_MAE": float(np.abs(pred[valid] - y[valid, j]).mean()),
        }
        predictions.append(pred)
        models.append(fit(x[valid], y[valid, j] - x[valid, j]))
    for row, (p, t) in zip(rows, zip(*predictions)):
        writer.writerow([name, row[0], row[1], *(v if np.isfinite(v) else None for v in row[4]),
                         p, t, pi(p, t), pi(*row[4])])
    print(name, len(rows), "составов,", len(set(groups)), "партий", json.dumps(summary))
    return dict(features=names, models=models, metrics=summary,
                ranges={key: max(r[2].get(key, 0) for r in rows) for key in names})


def train(args):
    rows = samples(args.xlsx)
    args.output.mkdir(parents=True, exist_ok=True)
    artifact = {}
    with (args.output / "validation.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "excel_row", "held_out_base", "P25", "KiSh", "P25_pred",
                         "KiSh_pred", "IP_pred", "IP_from_measurements"])
        artifact["theory"] = train_view(rows, "theory", writer)
        lab = [r for r in rows if all(k in AVAILABLE or k.startswith(METHOD) for k in r[2])]
        artifact["lab"] = train_view(lab, "lab", writer)
    (args.output / "models.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")


def predict(args):
    m = json.loads(args.model.read_text(encoding="utf-8"))[args.view]
    _, features = parse_recipe(args.recipe)
    unknown = set(features) - set(m["features"])
    if unknown:
        raise ValueError("В обучении этой версии отсутствуют: " + ", ".join(sorted(unknown)))
    if args.p25 <= 0 or not math.isfinite(args.p25 + args.kish):
        raise ValueError("Проверьте паспортные P25 и КиШ")
    x = np.array([args.p25, args.kish, *(features.get(k, 0) for k in m["features"])])
    p, t = [float(x[j] + correction(model, x)) for j, model in enumerate(m["models"])]
    index = pi(p, t)
    print(json.dumps(dict(P25=p, KiSh=t, IP=index,
                          meets_targets=index is not None and p >= 80 and t >= 50 and abs(index) <= 1,
                          above_observed_dose=[k for k, v in features.items() if v > m["ranges"][k]]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    training = cmds.add_parser("train")
    training.add_argument("xlsx", type=Path)
    training.add_argument("--output", type=Path, default=Path("results"))
    prediction = cmds.add_parser("predict")
    prediction.add_argument("--model", type=Path, default=Path("results/models.json"))
    prediction.add_argument("--view", choices=["lab", "theory"], default="lab")
    prediction.add_argument("--recipe", required=True)
    prediction.add_argument("--p25", type=float, required=True)
    prediction.add_argument("--kish", type=float, required=True)
    args = cli.parse_args()
    try:
        (train if args.command == "train" else predict)(args)
    except ValueError as err:
        cli.error(str(err))
