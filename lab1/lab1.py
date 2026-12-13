import json
import locale
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
try:
    locale.setlocale(locale.LC_NUMERIC, "uk_UA.UTF-8")
except locale.Error:
    locale.setlocale(locale.LC_NUMERIC, "Ukrainian_Ukraine")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13,
                     "axes.formatter.use_locale": True})

SEED = 42
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

UA = {
    "radius": "радіус", "texture": "текстура", "perimeter": "периметр",
    "area": "площа", "smoothness": "гладкість",
    "compactness": "компактність", "concavity": "увігнутість",
    "concave points": "увігн. точки", "symmetry": "симетрія",
    "fractal dimension": "фракт. розмірність",
}
PREFIX = {"mean": "сер.", "worst": "найгір.", "error": "похибка"}

NAMES = {
    "LR": "Логістична регресія",
    "NB": "Наївний Баєс",
    "SVM": "SVM",
    "RF": "Випадковий ліс",
    "DT": "Дерево рішень",
    "KNN": "k-NN",
}


def ua(name):
    words = name.split(" ")
    if words[0] in PREFIX:
        return PREFIX[words[0]] + " " + UA[" ".join(words[1:])]
    return PREFIX[words[-1]] + " " + UA[" ".join(words[:-1])]


def num(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=200)
    plt.close(fig)


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def base_models():
    return {
        "LR": scaled(LogisticRegression(max_iter=5000)),
        "NB": scaled(GaussianNB()),
        "SVM": scaled(SVC(random_state=SEED)),
        "RF": RandomForestClassifier(random_state=SEED),
        "DT": DecisionTreeClassifier(random_state=SEED),
        "KNN": scaled(KNeighborsClassifier()),
    }


def searches():
    m = "model__"
    return {
        "LR": GridSearchCV(
            scaled(LogisticRegression(solver="liblinear", max_iter=5000)),
            {m + "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
             m + "l1_ratio": [0.0, 1.0]},
            cv=CV, scoring="f1", n_jobs=-1),
        "NB": GridSearchCV(
            scaled(GaussianNB()),
            {m + "var_smoothing": np.logspace(-12, -1, 12)},
            cv=CV, scoring="f1", n_jobs=-1),
        "SVM": RandomizedSearchCV(
            scaled(SVC(random_state=SEED)),
            {m + "kernel": ["linear", "rbf", "poly"],
             m + "C": [0.1, 1, 10, 100, 500, 1000],
             m + "gamma": [1, 0.1, 0.01, 0.001, 0.0001],
             m + "degree": [2, 3, 4]},
            n_iter=40, cv=CV, scoring="f1", n_jobs=-1,
            random_state=SEED),
        "RF": RandomizedSearchCV(
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": list(range(50, 301, 50)),
             "min_samples_leaf": list(range(1, 11)),
             "max_features": ["sqrt", "log2", None],
             "max_depth": [None, 5, 10, 15]},
            n_iter=25, cv=CV, scoring="f1", n_jobs=-1,
            random_state=SEED),
        "DT": RandomizedSearchCV(
            DecisionTreeClassifier(random_state=SEED),
            {"criterion": ["gini", "entropy"],
             "max_depth": list(range(1, 21)),
             "min_samples_leaf": list(range(1, 21)),
             "max_features": ["sqrt", "log2", None]},
            n_iter=40, cv=CV, scoring="f1", n_jobs=-1,
            random_state=SEED),
        "KNN": GridSearchCV(
            scaled(KNeighborsClassifier()),
            {m + "n_neighbors": list(range(1, 32, 2)),
             m + "weights": ["uniform", "distance"],
             m + "p": [1, 2]},
            cv=CV, scoring="f1", n_jobs=-1),
    }


def scores(model, x, y):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def metrics(model, x, y):
    pred = model.predict(x)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, scores(model, x, y)),
    }


def short_params(params):
    out = {}
    for k, v in params.items():
        if isinstance(v, np.floating):
            v = float(v)
        out[k.replace("model__", "")] = v
    return out


def explore(x, y, res):
    counts = y.value_counts().sort_index()
    res["data"] = {
        "rows": int(x.shape[0]), "features": int(x.shape[1]),
        "benign": int(counts[0]), "malignant": int(counts[1]),
        "missing": int(x.isna().sum().sum()),
        "duplicates": int(x.duplicated().sum()),
    }
    labels = ["Доброякісна", "Злоякісна"]
    colors = ["#4c9a6a", "#c0504d"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    ax[0].bar(labels, counts.values, color=colors)
    for i, v in enumerate(counts.values):
        ax[0].text(i, v + 5, str(v), ha="center")
    ax[0].set_ylim(0, 400)
    ax[0].set_ylabel("Кількість зразків")
    ax[0].set_title("Розподіл класів")
    for a, col in zip(ax[1:], ["mean radius", "mean concave points"]):
        data = [x.loc[y == k, col] for k in (0, 1)]
        bp = a.boxplot(data, patch_artist=True)
        a.set_xticks([1, 2], labels)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        a.set_title(ua(col).capitalize())
    save(fig, "01_classes.png")

    mean_cols = [c for c in x.columns if c.startswith("mean")]
    corr = x[mean_cols].corr()
    corr.index = corr.columns = [ua(c) for c in mean_cols]
    fig, ax = plt.subplots(figsize=(10, 8))
    text = corr.map(lambda v: num(v, 2))
    sns.heatmap(corr, annot=text, fmt="", cmap="RdBu_r", vmin=-1,
                vmax=1, ax=ax, annot_kws={"size": 10})
    save(fig, "02_corr.png")
    pairs = corr.abs().where(np.triu(np.ones(corr.shape), 1) > 0)
    top = pairs.stack().sort_values(ascending=False).head(3)
    res["top_corr"] = [[a, b, round(float(v), 3)]
                       for (a, b), v in top.items()]
    target_corr = x.corrwith(y).abs().sort_values(ascending=False)
    res["target_corr"] = [[ua(k), round(float(v), 3)]
                          for k, v in target_corr.head(5).items()]


def pca_part(x_train, y_train, res):
    xs = StandardScaler().fit_transform(x_train)
    pca = PCA().fit(xs)
    ratio = pca.explained_variance_ratio_
    cum = np.cumsum(ratio)
    n95 = int(np.argmax(cum >= 0.95) + 1)
    res["pca"] = {"n95": n95, "cum95": float(cum[n95 - 1]),
                  "pc1": float(ratio[0]), "pc2": float(ratio[1]),
                  "first10": [round(float(r), 4) for r in ratio[:10]]}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    idx = np.arange(1, len(ratio) + 1)
    ax.bar(idx, ratio, color="#5b8bc6", label="Частка компоненти")
    ax.step(idx, cum, where="mid", color="#c0504d",
            label="Накопичена частка")
    ax.axhline(0.95, ls="--", color="gray")
    ax.axvline(n95, ls=":", color="gray")
    ax.set_xlabel("Номер головної компоненти")
    ax.set_ylabel("Пояснена дисперсія")
    ax.legend(loc="center right")
    save(fig, "03_pca.png")

    xy = PCA(n_components=2).fit_transform(xs)
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(xy)
    res["pca"]["kmeans_ari"] = float(
        adjusted_rand_score(y_train, km.labels_))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    names = {0: "Доброякісна", 1: "Злоякісна"}
    for k, c in ((0, "#4c9a6a"), (1, "#c0504d")):
        m = y_train.values == k
        ax[0].scatter(xy[m, 0], xy[m, 1], s=12, c=c, label=names[k])
    ax[0].set_title("Справжні класи")
    ax[0].legend()
    for k, c in ((0, "#e3a33b"), (1, "#5b8bc6")):
        m = km.labels_ == k
        ax[1].scatter(xy[m, 0], xy[m, 1], s=12, c=c,
                      label=f"Кластер {k + 1}")
    ax[1].scatter(*km.cluster_centers_.T, marker="X", s=150, c="k")
    ax[1].set_title("Кластери K-середніх")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("ГК 1")
    ax[0].set_ylabel("ГК 2")
    save(fig, "04_pca2d.png")


def knn_elbow(x_train, y_train, res):
    ks = list(range(1, 41))
    err = []
    for k in ks:
        model = scaled(KNeighborsClassifier(n_neighbors=k))
        acc = cross_val_score(model, x_train, y_train, cv=CV)
        err.append(1 - acc.mean())
    res["knn_elbow"] = {"k": ks, "err": err}
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(ks, err, marker="o", ms=4, color="#5b8bc6")
    ax.set_xlabel("Кількість сусідів k")
    ax.set_ylabel("Частка помилок (CV)")
    ax.grid(alpha=0.3)
    save(fig, "05_knn_k.png")


def plot_results(tuned, x_test, y_test, base, res):
    fig, axs = plt.subplots(2, 3, figsize=(11, 7))
    for a, (key, model) in zip(axs.ravel(), tuned.items()):
        cm = confusion_matrix(y_test, model.predict(x_test))
        sns.heatmap(cm, annot=True, fmt="d", cbar=False, cmap="Blues",
                    ax=a, annot_kws={"size": 15},
                    xticklabels=["Добр.", "Злоякіс."],
                    yticklabels=["Добр.", "Злоякіс."])
        a.set_title(NAMES[key])
        a.set_xlabel("Прогноз")
        a.set_ylabel("Факт")
    save(fig, "06_confusion.png")

    fig, ax = plt.subplots(figsize=(8, 7))
    for key, model in tuned.items():
        fpr, tpr, _ = roc_curve(y_test, scores(model, x_test, y_test))
        auc = res["tuned"][key]["auc"]
        ax.plot(fpr, tpr, lw=1.6, label=f"{NAMES[key]} (AUC = {num(auc)})")
    ax.plot([0, 1], [0, 1], ls="--", color="gray")
    ax.set_xlabel("Частка хибнопозитивних (FPR)")
    ax.set_ylabel("Частка істиннопозитивних (TPR)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, "07_roc.png")

    keys = list(tuned)
    f_base = [res["base"][k]["f1"] for k in keys]
    f_tuned = [res["tuned"][k]["f1"] for k in keys]
    pos = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(pos - 0.2, f_base, 0.4, label="За замовчуванням",
           color="#a6a6a6")
    ax.bar(pos + 0.2, f_tuned, 0.4, label="Після налаштування",
           color="#5b8bc6")
    for i, (a, b) in enumerate(zip(f_base, f_tuned)):
        ax.text(i - 0.2, a + 0.003, num(a), ha="center", fontsize=10)
        ax.text(i + 0.2, b + 0.003, num(b), ha="center", fontsize=10)
    ax.set_xticks(pos, [NAMES[k] for k in keys])
    ax.set_ylim(0.85, 1.03)
    ax.set_ylabel("F1 (тестова вибірка)")
    ax.legend(loc="upper center", ncol=2)
    save(fig, "08_f1.png")

    rf = tuned["RF"].best_estimator_
    imp = pd.Series(rf.feature_importances_, index=x_test.columns)
    imp = imp.sort_values().tail(10)
    res["rf_importance"] = [[ua(k), round(float(v), 4)]
                            for k, v in imp[::-1].items()]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh([ua(k) for k in imp.index], imp.values, color="#5b8bc6")
    ax.set_xlabel("Важливість ознаки")
    save(fig, "09_importance.png")


def main():
    FIGS.mkdir(exist_ok=True)
    raw = load_breast_cancer(as_frame=True)
    x = raw.data
    y = (1 - raw.target).rename("malignant")
    res = {}
    explore(x, y, res)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED)
    res["split"] = {"train": len(x_train), "test": len(x_test),
                    "test_benign": int((y_test == 0).sum()),
                    "test_malignant": int((y_test == 1).sum())}
    print("Набір даних:", res["data"])
    print("Поділ:", res["split"])

    pca_part(x_train, y_train, res)
    print("PCA:", res["pca"])
    knn_elbow(x_train, y_train, res)

    res["base"] = {}
    for key, model in base_models().items():
        model.fit(x_train, y_train)
        res["base"][key] = metrics(model, x_test, y_test)

    res["tuned"], res["params"], res["cv"] = {}, {}, {}
    res["report"] = {}
    tuned = searches()
    for key, search in tuned.items():
        search.fit(x_train, y_train)
        best = search.best_index_
        res["params"][key] = short_params(search.best_params_)
        res["cv"][key] = {
            "mean": float(search.cv_results_["mean_test_score"][best]),
            "std": float(search.cv_results_["std_test_score"][best]),
        }
        res["tuned"][key] = metrics(search, x_test, y_test)
        pred = search.predict(x_test)
        res["report"][key] = classification_report(
            y_test, pred, output_dict=True)
        res["report"][key]["cm"] = confusion_matrix(
            y_test, pred).tolist()

    plot_results(tuned, x_test, y_test, base_models(), res)

    print()
    head = f"{'Модель':22}{'Acc':>8}{'Prec':>8}{'Rec':>8}"
    print(head + f"{'F1':>8}{'AUC':>8}{'CV F1':>9}")
    for key in tuned:
        m = res["tuned"][key]
        print(f"{NAMES[key]:22}{m['accuracy']:8.4f}"
              f"{m['precision']:8.4f}{m['recall']:8.4f}"
              f"{m['f1']:8.4f}{m['auc']:8.4f}"
              f"{res['cv'][key]['mean']:9.4f}")
    print()
    for key in tuned:
        print(NAMES[key], res["params"][key])
    best = max(res["cv"], key=lambda k: res["cv"][k]["mean"])
    res["best_cv"] = best
    print("\nНайкраща модель за CV F1:", NAMES[best])

    with open(HERE / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
