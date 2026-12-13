import json
import locale
import time
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
try:
    locale.setlocale(locale.LC_NUMERIC, "uk_UA.UTF-8")
except locale.Error:
    locale.setlocale(locale.LC_NUMERIC, "Ukrainian_Ukraine")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13,
                     "axes.formatter.use_locale": True})

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
DATA = HERE / "data" / "groceries.csv"
MIN_SUPPORT = 0.01
MIN_CONF = 0.3
COLORS = ["#5b8bc6", "#c0504d", "#4c9a6a", "#e3a33b"]

UA = {
    "beef": "яловичина", "berries": "ягоди", "bottled beer": "пиво (пляш.)",
    "bottled water": "вода (пляш.)", "brown bread": "чорний хліб",
    "butter": "вершкове масло", "butter milk": "маслянка",
    "canned beer": "пиво (банка)", "chicken": "курятина",
    "chocolate": "шоколад", "citrus fruit": "цитрусові", "coffee": "кава",
    "cream cheese": "вершковий сир", "curd": "кисломолочний сир",
    "dessert": "десерт", "domestic eggs": "яйця",
    "frankfurter": "сосиски", "frozen vegetables": "заморожені овочі",
    "fruit/vegetable juice": "сік", "ham": "шинка",
    "hamburger meat": "фарш", "hard cheese": "твердий сир",
    "hygiene articles": "засоби гігієни",
    "long life bakery product": "випічка трив. зберіг.",
    "margarine": "маргарин", "napkins": "серветки",
    "newspapers": "газети", "oil": "олія", "onions": "цибуля",
    "other vegetables": "інші овочі", "pastry": "випічка",
    "pip fruit": "яблука/груші", "pork": "свинина",
    "rolls/buns": "булочки", "root vegetables": "коренеплоди",
    "sausage": "ковбаса", "shopping bags": "пакети",
    "sliced cheese": "сир скибочками", "soda": "газована вода",
    "sugar": "цукор", "tropical fruit": "тропічні фрукти",
    "waffles": "вафлі", "whipped/sour cream": "вершки/сметана",
    "white bread": "білий хліб", "whole milk": "незбиране молоко",
    "yogurt": "йогурт", "canned fish": "рибні консерви",
    "frozen meals": "заморожені страви", "salty snack": "солоні снеки",
    "specialty chocolate": "шоколадні вироби", "misc. beverages": "напої",
    "UHT-milk": "ультрапаст. молоко", "candy": "цукерки",
    "red/blush wine": "червоне вино", "cat food": "корм для котів",
    "meat": "м’ясо", "ice cream": "морозиво", "cereals": "пластівці",
}

BASKETS = [
    ["whole milk", "yogurt"],
    ["root vegetables", "citrus fruit"],
    ["butter", "other vegetables"],
    ["rolls/buns", "sausage"],
    ["beef"],
    ["bottled beer"],
]


def ua(item):
    return UA.get(item, item)


def uas(items):
    return ", ".join(ua(i) for i in sorted(items))


def num(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=200)
    plt.close(fig)


def load():
    txns = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            items = [i.strip() for i in line.split(",") if i.strip()]
            if items:
                txns.append(sorted(set(items)))
    return txns


def eclat(onehot, min_support):
    n = len(onehot)
    tids = {}
    for col in onehot.columns:
        bits = 0
        for i in np.flatnonzero(onehot[col].values):
            bits |= 1 << int(i)
        tids[col] = bits
    min_count = min_support * n
    start = [(frozenset([c]), b) for c, b in sorted(tids.items())
             if b.bit_count() >= min_count]
    found = []

    def grow(prefix):
        for i, (items, bits) in enumerate(prefix):
            found.append((items, bits.bit_count() / n))
            nxt = []
            for other, obits in prefix[i + 1:]:
                common = bits & obits
                if common.bit_count() >= min_count:
                    nxt.append((items | other, common))
            if nxt:
                grow(nxt)

    grow(start)
    return pd.DataFrame(found, columns=["itemsets", "support"])


def manual_metrics(onehot, a, b):
    n = len(onehot)
    sa = onehot[a].sum() / n
    sb = onehot[b].sum() / n
    sab = (onehot[a] & onehot[b]).sum() / n
    conf = sab / sa
    return {"a": a, "b": b, "support_a": sa, "support_b": sb,
            "support_ab": sab, "confidence": conf, "lift": conf / sb,
            "leverage": sab - sa * sb,
            "conviction": (1 - sb) / (1 - conf)}


def make_rules(itemsets, n):
    rules = association_rules(itemsets, metric="confidence",
                              min_threshold=MIN_CONF,
                              num_itemsets=n)
    rules = rules[rules["lift"] > 1]
    return rules.sort_values(["lift", "confidence"], ascending=False)


def rule_key(rules):
    return set(zip(rules["antecedents"], rules["consequents"]))


def recommend(basket, rules, top=3):
    basket = set(basket)
    scores = {}
    for _, r in rules.iterrows():
        if r["antecedents"] <= basket:
            for item in r["consequents"] - basket:
                best = scores.get(item)
                cand = (r["confidence"], r["lift"], r["antecedents"])
                if best is None or cand[:2] > best[:2]:
                    scores[item] = cand
    order = sorted(scores.items(), key=lambda kv: kv[1][:2], reverse=True)
    return [(item, c, lift, set(ant))
            for item, (c, lift, ant) in order[:top]]


def explore(txns, onehot, res):
    sizes = np.array([len(t) for t in txns])
    freq = onehot.mean().sort_values(ascending=False)
    res["data"] = {"transactions": len(txns), "items": onehot.shape[1],
                   "mean_size": float(sizes.mean()),
                   "median_size": float(np.median(sizes)),
                   "max_size": int(sizes.max()),
                   "single": int((sizes == 1).sum())}
    res["top_items"] = [[k, ua(k), int(onehot[k].sum()), float(v)]
                        for k, v in freq.head(10).items()]
    top = freq.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh([ua(k) for k in top.index], top.values, color=COLORS[0])
    ax.axvline(MIN_SUPPORT, ls="--", color=COLORS[1])
    ax.set_xlabel("Підтримка (частка чеків)")
    save(fig, "01_top_items.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(sizes, bins=range(1, 34), color=COLORS[0], edgecolor="white")
    ax.set_xlabel("Кількість товарів у чеку")
    ax.set_ylabel("Кількість чеків")
    save(fig, "02_sizes.png")
    above = int((freq >= MIN_SUPPORT).sum())
    res["items_above"] = above


def timing(onehot, res):
    supports = [0.03, 0.02, 0.015, 0.01, 0.0075, 0.005]
    algos = {"Apriori": lambda s: apriori(onehot, min_support=s,
                                          use_colnames=True),
             "FP-Growth": lambda s: fpgrowth(onehot, min_support=s,
                                             use_colnames=True),
             "Eclat": lambda s: eclat(onehot, s)}
    rows = []
    for s in supports:
        row = {"support": s}
        for name, fn in algos.items():
            best = None
            for _ in range(3):
                t0 = time.perf_counter()
                found = fn(s)
                dt = time.perf_counter() - t0
                best = dt if best is None else min(best, dt)
            row[name] = best
            row["count"] = len(found)
        rows.append(row)
    res["timing"] = rows
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = [r["support"] * 100 for r in rows]
    for i, name in enumerate(algos):
        ax[0].plot(xs, [r[name] for r in rows], marker="o",
                   color=COLORS[i], label=name)
    ax[0].set_xlabel("Мінімальна підтримка, %")
    ax[0].set_ylabel("Час пошуку, с")
    ax[0].invert_xaxis()
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].bar([num(x, 2) for x in xs], [r["count"] for r in rows],
              color=COLORS[0])
    ax[1].set_xlabel("Мінімальна підтримка, %")
    ax[1].set_ylabel("Кількість частих наборів")
    save(fig, "03_timing.png")


def plot_rules(rules):
    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(rules["support"], rules["confidence"],
                    c=rules["lift"], cmap="viridis", s=40)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Ліфт")
    ax.set_xlabel("Підтримка")
    ax.set_ylabel("Достовірність")
    ax.grid(alpha=0.3)
    save(fig, "04_rules_scatter.png")

    top = rules.head(10)[::-1]
    labels = [f"{uas(a)} → {uas(c)}"
              for a, c in zip(top["antecedents"], top["consequents"])]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(labels, top["lift"], color=COLORS[2])
    for i, (lift, conf) in enumerate(zip(top["lift"], top["confidence"])):
        ax.text(lift + 0.03, i, f"достов. {num(conf, 2)}",
                va="center", fontsize=11)
    ax.set_xlabel("Ліфт")
    ax.set_xlim(0, top["lift"].max() + 0.7)
    save(fig, "05_top_rules.png")

    cons = rules["consequents"].apply(uas).value_counts().head(8)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(cons.index, cons.values, color=COLORS[3])
    ax.set_xlabel("Кількість правил із цим наслідком")
    save(fig, "06_consequents.png")


def rule_rows(rules, k):
    out = []
    for _, r in rules.head(k).iterrows():
        out.append([uas(r["antecedents"]), uas(r["consequents"]),
                    float(r["support"]), float(r["confidence"]),
                    float(r["lift"])])
    return out


def main():
    FIGS.mkdir(exist_ok=True)
    txns = load()
    te = TransactionEncoder()
    onehot = pd.DataFrame(te.fit(txns).transform(txns), columns=te.columns_)
    n = len(onehot)
    res = {"min_support": MIN_SUPPORT, "min_conf": MIN_CONF}
    explore(txns, onehot, res)
    print("Набір даних:", res["data"])

    res["manual"] = manual_metrics(onehot, "other vegetables", "whole milk")
    res["manual2"] = manual_metrics(onehot, "whole milk", "other vegetables")
    print("Приклад обчислення:", res["manual"])

    t0 = time.perf_counter()
    fi_ap = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True)
    t_ap = time.perf_counter() - t0
    t0 = time.perf_counter()
    fi_fp = fpgrowth(onehot, min_support=MIN_SUPPORT, use_colnames=True)
    t_fp = time.perf_counter() - t0
    t0 = time.perf_counter()
    fi_ec = eclat(onehot, MIN_SUPPORT)
    t_ec = time.perf_counter() - t0

    rules = {}
    res["algos"] = {}
    for name, fi, dt in (("Apriori", fi_ap, t_ap), ("FP-Growth", fi_fp, t_fp),
                         ("Eclat", fi_ec, t_ec)):
        rules[name] = make_rules(fi, n)
        lens = fi["itemsets"].apply(len).value_counts().sort_index()
        res["algos"][name] = {"itemsets": len(fi), "time": dt,
                              "by_len": {int(k): int(v)
                                         for k, v in lens.items()},
                              "rules": len(rules[name])}
    same_sets = (set(fi_ap["itemsets"]) == set(fi_fp["itemsets"])
                 == set(fi_ec["itemsets"]))
    same_rules = (rule_key(rules["Apriori"]) == rule_key(rules["FP-Growth"])
                  == rule_key(rules["Eclat"]))
    res["same_sets"], res["same_rules"] = same_sets, same_rules

    top_sets = fi_ap[fi_ap["itemsets"].apply(len) >= 2]
    top_sets = top_sets.sort_values("support", ascending=False).head(8)
    res["top_pairs"] = [[uas(s), float(v)]
                        for s, v in zip(top_sets["itemsets"],
                                        top_sets["support"])]
    triples = fi_ap[fi_ap["itemsets"].apply(len) == 3]
    triples = triples.sort_values("support", ascending=False).head(5)
    res["top_triples"] = [[uas(s), float(v)]
                          for s, v in zip(triples["itemsets"],
                                          triples["support"])]

    main_rules = rules["Apriori"]
    res["rules_lift"] = rule_rows(main_rules, 10)
    by_conf = main_rules.sort_values("confidence", ascending=False)
    res["rules_conf"] = rule_rows(by_conf, 10)
    res["rules_stats"] = {
        "lift_max": float(main_rules["lift"].max()),
        "conf_max": float(main_rules["confidence"].max()),
        "to_milk": int(main_rules["consequents"].apply(
            lambda c: "whole milk" in c).sum()),
        "to_veg": int(main_rules["consequents"].apply(
            lambda c: "other vegetables" in c).sum()),
        "ante_len": main_rules["antecedents"].apply(
            len).value_counts().sort_index().to_dict(),
    }
    plot_rules(main_rules)
    timing(onehot, res)

    res["recs"] = []
    print("\nРекомендації:")
    for basket in BASKETS:
        recs = recommend(basket, main_rules)
        res["recs"].append([uas(basket),
                            [[ua(i), c, lift, uas(a)]
                             for i, c, lift, a in recs]])
        print(" ", uas(basket), "->",
              "; ".join(f"{ua(i)} ({c:.2f})" for i, c, _, _ in recs)
              or "немає правил")

    print("\nАлгоритм   Наборів  Правил  Час, с")
    for name, a in res["algos"].items():
        print(f"{name:10}{a['itemsets']:8d}{a['rules']:8d}"
              f"{a['time']:9.3f}")
    print("Однакові набори:", same_sets, " Однакові правила:", same_rules)
    print("\nТоп-10 правил за ліфтом:")
    for a, c, s, conf, lift in res["rules_lift"]:
        print(f"  {a} -> {c}: s={s:.3f} c={conf:.3f} l={lift:.2f}")

    with open(HERE / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
