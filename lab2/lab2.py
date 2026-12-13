import json
import locale
import warnings
from itertools import product
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster import hierarchy
from sklearn.cluster import (DBSCAN, AffinityPropagation,
                             AgglomerativeClustering, Birch, KMeans,
                             MeanShift, MiniBatchKMeans, estimate_bandwidth)
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             silhouette_score)
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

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
KS = list(range(2, 11))
COLORS = ["#5b8bc6", "#c0504d", "#4c9a6a", "#e3a33b", "#8064a2",
          "#4bacc6", "#7f7f7f", "#f79646", "#9bbb59", "#1f497d"]

UA = {
    "alcohol": "алкоголь", "malic_acid": "яблучна кислота",
    "ash": "зола", "alcalinity_of_ash": "лужність золи",
    "magnesium": "магній", "total_phenols": "феноли (усього)",
    "flavanoids": "флавоноїди", "nonflavanoid_phenols": "нефлав. феноли",
    "proanthocyanins": "проантоціаніни",
    "color_intensity": "інтенсивність кольору", "hue": "відтінок",
    "od280/od315_of_diluted_wines": "OD280/OD315",
    "proline": "пролін",
}


def num(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=200)
    plt.close(fig)


def quality(x, labels, y=None):
    labels = np.asarray(labels)
    mask = labels != -1
    k = len(set(labels[mask]))
    out = {"clusters": k, "noise": int((~mask).sum()),
           "sil": float("nan"), "ch": float("nan")}
    if k >= 2:
        out["sil"] = float(silhouette_score(x[mask], labels[mask]))
        out["ch"] = float(calinski_harabasz_score(x[mask], labels[mask]))
    if y is not None:
        out["ari"] = float(adjusted_rand_score(y, labels))
    return out


def plot_scores(rows, name, xlabel, xs=None):
    xs = xs if xs is not None else KS
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xs, [r["sil"] for r in rows], marker="o", color=COLORS[0])
    ax[1].plot(xs, [r["ch"] for r in rows], marker="s", color=COLORS[1])
    ax[0].set_ylabel("Коефіцієнт силуету")
    ax[1].set_ylabel("Індекс Калінського–Харабаза")
    for a in ax:
        a.set_xlabel(xlabel)
        a.grid(alpha=0.3)
    save(fig, name)


def scatter(ax, xy, labels, title, word="Кластер"):
    labels = np.asarray(labels)
    for i, lab in enumerate(sorted(set(labels))):
        m = labels == lab
        if lab == -1:
            ax.scatter(xy[m, 0], xy[m, 1], s=18, c="lightgray",
                       marker="x", label="Шум")
        else:
            ax.scatter(xy[m, 0], xy[m, 1], s=18, c=COLORS[i % 10],
                       label=f"{word} {lab + 1}")
    ax.set_title(title)
    ax.set_xlabel("ГК 1")
    ax.legend(fontsize=10, loc="best")


def explore(df, y, res):
    res["data"] = {"rows": int(df.shape[0]), "features": int(df.shape[1]),
                   "missing": int(df.isna().sum().sum()),
                   "duplicates": int(df.duplicated().sum()),
                   "classes": np.bincount(y).tolist()}
    desc = df.describe().T[["mean", "std", "min", "max"]]
    res["describe"] = [[UA[k], *[round(float(v), 2) for v in row]]
                       for k, row in desc.iterrows()]

    fig, axs = plt.subplots(3, 5, figsize=(13, 8))
    for a, col in zip(axs.ravel(), df.columns):
        a.hist(df[col], bins=20, color=COLORS[0], edgecolor="white")
        a.set_title(UA[col], fontsize=12)
        a.tick_params(labelsize=9)
    for a in axs.ravel()[len(df.columns):]:
        a.axis("off")
    save(fig, "01_hist.png")

    corr = df.corr()
    corr.index = corr.columns = [UA[c] for c in df.columns]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=corr.map(lambda v: num(v, 2)), fmt="",
                cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 10})
    save(fig, "02_corr.png")
    pairs = corr.where(np.triu(np.ones(corr.shape), 1) > 0).stack()
    top = pairs.abs().sort_values(ascending=False).head(3)
    res["top_corr"] = [[a, b, round(float(pairs[(a, b)]), 3)]
                       for a, b in top.index]


def kmeans_part(x, y, res):
    inertia, rows = [], []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x)
        inertia.append(float(km.inertia_))
        if k >= 2:
            rows.append(quality(x, km.labels_))
    res["elbow"] = inertia
    res["kmeans_k"] = rows
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(range(1, 11), inertia, marker="s", color=COLORS[0])
    ax.axvline(3, ls="--", color="gray")
    ax.set_xlabel("Кількість кластерів k")
    ax.set_ylabel("Інерція (сума квадратів)")
    ax.grid(alpha=0.3)
    save(fig, "03_elbow.png")
    plot_scores(rows, "04_kmeans_scores.png", "Кількість кластерів k")


def gmm_part(x, res):
    types = ["full", "tied", "diag", "spherical"]
    bic = {t: [] for t in types}
    for t in types:
        for k in range(1, 11):
            g = GaussianMixture(n_components=k, covariance_type=t,
                                random_state=SEED).fit(x)
            bic[t].append(float(g.bic(x)))
    res["gmm_bic"] = bic
    names = {"full": "повна", "tied": "спільна", "diag": "діагональна",
             "spherical": "сферична"}
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, t in enumerate(types):
        ax.plot(range(1, 11), bic[t], marker="o", color=COLORS[i],
                label=f"Коваріація: {names[t]}")
    ax.set_xlabel("Кількість компонент")
    ax.set_ylabel("BIC")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "05_gmm_bic.png")
    best = min(((t, int(np.argmin(v)) + 1, min(v)) for t, v in bic.items()),
               key=lambda r: r[2])
    res["gmm_best"] = {"type": best[0], "k": best[1]}
    return best[0], best[1]


def dbscan_part(x, res):
    k = 2 * x.shape[1]
    nn = NearestNeighbors(n_neighbors=k).fit(x)
    dist = np.sort(nn.kneighbors(x)[0][:, -1])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(dist, color=COLORS[0])
    ax.set_xlabel("Точки, відсортовані за відстанню")
    ax.set_ylabel(f"Відстань до {k}-го сусіда")
    ax.grid(alpha=0.3)
    save(fig, "06_kdist.png")
    res["kdist"] = {"k": k, "q90": float(np.quantile(dist, 0.9))}

    eps_values = [round(v, 1) for v in np.arange(1.8, 3.01, 0.2)]
    min_samples = [3, 5, 8, 10, 15]
    grid = []
    for eps, ms in product(eps_values, min_samples):
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(x)
        q = quality(x, lab)
        q.update({"eps": eps, "min_samples": ms})
        grid.append(q)
    res["dbscan_grid"] = grid
    tab = pd.DataFrame(grid)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for a, col, title in ((ax[0], "clusters", "Кількість кластерів"),
                          (ax[1], "noise", "Кількість точок шуму")):
        piv = tab.pivot(index="min_samples", columns="eps", values=col)
        piv.columns = [num(c, 1) for c in piv.columns]
        sns.heatmap(piv, annot=True, fmt="d", cmap="Blues", cbar=False,
                    ax=a)
        a.set_title(title)
        a.set_xlabel("eps")
        a.set_ylabel("min_samples")
    save(fig, "07_dbscan_grid.png")
    best = pick_dbscan(grid, len(x))
    res["dbscan_best"] = best
    return best["eps"], best["min_samples"]


def pick_dbscan(grid, n):
    ok = [g for g in grid if g["clusters"] >= 2 and g["noise"] <= 0.25 * n]
    return max(ok, key=lambda g: g["sil"])


def dbscan_2d(xy):
    grid = []
    for eps, ms in product([0.3, 0.4, 0.5, 0.6, 0.7], [5, 8, 10, 15]):
        q = quality(xy, DBSCAN(eps=eps, min_samples=ms).fit_predict(xy))
        q.update({"eps": eps, "min_samples": ms})
        grid.append(q)
    return pick_dbscan(grid, len(xy))


def agglo_part(x, res):
    z = hierarchy.linkage(x, "ward")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    hierarchy.dendrogram(z, ax=ax, no_labels=True, color_threshold=20)
    ax.axhline(20, ls="--", color="gray")
    ax.set_ylabel("Відстань об’єднання (Ward)")
    save(fig, "08_dendrogram.png")
    rows = []
    for k in KS:
        lab = AgglomerativeClustering(n_clusters=k).fit_predict(x)
        rows.append(quality(x, lab))
    res["agglo_k"] = rows
    plot_scores(rows, "09_agglo_scores.png", "Кількість кластерів k")


def meanshift_part(x, res):
    rows, qs = [], [0.1, 0.15, 0.2, 0.25, 0.3, 0.35]
    for q in qs:
        bw = estimate_bandwidth(x, quantile=q, random_state=SEED)
        lab = MeanShift(bandwidth=bw).fit_predict(x)
        r = quality(x, lab)
        r.update({"quantile": q, "bandwidth": float(bw),
                  "sizes": sorted(np.bincount(lab).tolist(), reverse=True)})
        rows.append(r)
    res["meanshift_grid"] = rows
    ok = [r for r in rows if r["clusters"] >= 2]
    best = max(ok, key=lambda r: r["ch"])
    return best["bandwidth"]


def compare(x, y, settings, res):
    labels, rows = {}, []
    for name, model in settings.items():
        if hasattr(model, "fit_predict"):
            lab = model.fit_predict(x)
        else:
            lab = model.fit(x).predict(x)
        labels[name] = lab
        q = quality(x, lab, y)
        q["model"] = name
        rows.append(q)
    return labels, rows


def plot_compare(rows, name):
    names = [r["model"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 5))
    keys = (("sil", "Коефіцієнт силуету"),
            ("ch", "Індекс Калінського–Харабаза"),
            ("ari", "ARI (порівняння з сортами)"))
    for a, (k, title) in zip(ax, keys):
        a.barh(names, [r[k] for r in rows], color=COLORS[0])
        a.set_title(title)
        a.invert_yaxis()
        a.grid(axis="x", alpha=0.3)
    for a in ax[1:]:
        a.set_yticklabels([])
    save(fig, name)


def main():
    FIGS.mkdir(exist_ok=True)
    raw = load_wine(as_frame=True)
    df, y = raw.data, raw.target.values
    res = {}
    explore(df, y, res)
    x = StandardScaler().fit_transform(df)
    print("Набір даних:", res["data"])

    kmeans_part(x, y, res)
    cov, n_gmm = gmm_part(x, res)
    eps, ms = dbscan_part(x, res)
    agglo_part(x, res)
    bw = meanshift_part(x, res)
    res["meanshift_bw"] = bw

    settings = {
        "K-Means": KMeans(n_clusters=3, n_init=10, random_state=SEED),
        "Mini Batch K-Means": MiniBatchKMeans(n_clusters=3, n_init=10,
                                              random_state=SEED),
        "GMM": GaussianMixture(n_components=n_gmm, covariance_type=cov,
                               random_state=SEED),
        "BGMM": BayesianGaussianMixture(
            n_components=6, covariance_type="spherical", max_iter=1000,
            random_state=SEED),
        "Mean Shift": MeanShift(bandwidth=bw),
        "Affinity Propagation": AffinityPropagation(random_state=SEED),
        "BIRCH": Birch(n_clusters=3, threshold=0.5),
        "DBSCAN": DBSCAN(eps=eps, min_samples=ms),
        "Agglomerative": AgglomerativeClustering(n_clusters=3),
    }
    labels, rows = compare(x, y, settings, res)
    weights = np.sort(settings["BGMM"].weights_)[::-1]
    res["bgmm_weights"] = [round(float(w), 3) for w in weights]
    res["compare"] = rows
    plot_compare(rows, "10_compare.png")

    pca = PCA(n_components=2).fit(x)
    xy = pca.transform(x)
    res["pca_ratio"] = pca.explained_variance_ratio_.tolist()
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True,
                            sharey=True)
    scatter(axs[0, 0], xy, y, "Справжні сорти (для перевірки)", "Сорт")
    for a, name in zip(axs.ravel()[1:], ["K-Means", "GMM", "DBSCAN"]):
        scatter(a, xy, labels[name], name)
    for a in axs[:, 0]:
        a.set_ylabel("ГК 2")
    save(fig, "11_clusters_pca.png")

    best_2d = dbscan_2d(xy)
    res["dbscan_2d"] = best_2d
    settings_2d = {
        "K-Means": KMeans(n_clusters=3, n_init=10, random_state=SEED),
        "Mean Shift": MeanShift(bandwidth=estimate_bandwidth(
            xy, quantile=0.2, random_state=SEED)),
        "DBSCAN": DBSCAN(eps=best_2d["eps"],
                         min_samples=best_2d["min_samples"]),
    }
    labels_2d, rows_2d = compare(xy, y, settings_2d, res)
    res["compare_2d"] = rows_2d
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
    for a, name in zip(axs, settings_2d):
        scatter(a, xy, labels_2d[name], name + " (2 ГК)")
    axs[0].set_ylabel("ГК 2")
    save(fig, "12_clusters_2d.png")

    km = labels["K-Means"]
    prof = df.assign(cluster=km + 1).groupby("cluster").mean()
    res["profile"] = {UA[c]: [round(float(v), 2) for v in prof[c]]
                      for c in prof.columns}
    res["cluster_sizes"] = np.bincount(km).tolist()
    res["crosstab"] = pd.crosstab(km + 1, y + 1).values.tolist()

    print()
    print(f"{'Модель':22}{'k':>4}{'Шум':>6}{'Силует':>9}"
          f"{'CH':>10}{'ARI':>8}")
    for r in rows + rows_2d:
        print(f"{r['model']:22}{r['clusters']:4d}{r['noise']:6d}"
              f"{r['sil']:9.3f}{r['ch']:10.1f}{r['ari']:8.3f}")
    print("\nDBSCAN: eps =", eps, "min_samples =", ms)
    print("GMM:", cov, n_gmm, " Mean Shift bandwidth =", round(bw, 3))
    print("Розміри кластерів K-Means:", res["cluster_sizes"])

    with open(HERE / "results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
