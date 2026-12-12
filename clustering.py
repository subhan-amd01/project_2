"""
K-Means + UMAP Toolkit  (news clustering project)

  1. KMeansScratch                : apna K-Means (k-means++, n_init, empty-cluster fix)
  2. find_optimal_k               : elbow + silhouette + Davies-Bouldin + Calinski-Harabasz
  3. evaluate_clustering          : internal (aur optional external) metrics + silhouette plot
  4. plot_clusters / plot_kmeans_steps : visualisation (2D se zyada dims par PCA)
  5. cluster_text_embeddings      : seedha embeddings par KMeans (purana tareeqa)
  6. cluster_text_embeddings_umap : UMAP + KMeans ya HDBSCAN (naya tareeqa)

Har plot PNG mein save hota hai (aur chahein to screen par bhi dikhta hai).
Install:  pip install numpy pandas scikit-learn matplotlib umap-learn
"""
import hashlib
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from sklearn.metrics import (silhouette_score, silhouette_samples,
                             davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)

SHOW_PLOTS = True      # False = sirf PNG save hogi, window nahi khulegi


# ============================================================
# 0. Helper: plot save + show
# ============================================================
def _save_show(save_path=None, dpi=200):
    """Pehle save, phir show (show ke baad save karein to khali image banti hai)."""
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print("Saved plot:", save_path)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# ============================================================
# 1. K-Means from scratch
# ============================================================
def _sq_dists(X, C):
    """Fast squared euclidean distances, shape (n_samples, n_centroids)."""
    d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d, 0)


class KMeansScratch:
    def __init__(self, n_clusters=3, init="k-means++", n_init=5,
                 max_iter=100, tol=1e-4, random_state=None):
        self.n_clusters, self.init, self.n_init = n_clusters, init, n_init
        self.max_iter, self.tol, self.random_state = max_iter, tol, random_state

    def _init_centroids(self, X, rng):
        n, K = len(X), self.n_clusters
        if self.init == "random":
            return X[rng.choice(n, K, replace=False)].copy()
        # k-means++: naya centroid door wale points ko zyada probability se chunta hai
        C = [X[rng.integers(n)]]
        d2 = _sq_dists(X, np.array(C)).min(1)
        for _ in range(1, K):
            total = d2.sum()
            p = d2 / total if total > 0 else None
            C.append(X[rng.choice(n, p=p)])
            d2 = np.minimum(d2, _sq_dists(X, C[-1][None, :])[:, 0])
        return np.array(C)

    def _single_run(self, X, rng):
        C = self._init_centroids(X, rng)
        history, movement = [C.copy()], []
        for _ in range(self.max_iter):
            D = _sq_dists(X, C)
            labels = D.argmin(1)
            newC = C.copy()
            for k in range(self.n_clusters):
                mask = labels == k
                # empty cluster ho jaye to sab se door wala point utha lo
                newC[k] = X[mask].mean(0) if mask.any() else X[D.min(1).argmax()]
            move = np.linalg.norm(newC - C, axis=1).sum()
            movement.append(move)
            C = newC
            history.append(C.copy())
            if move < self.tol:
                break
        D = _sq_dists(X, C)
        return C, D.argmin(1), D.min(1).sum(), history, movement

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):          # n_init baar chala kar best inertia lo
            run = self._single_run(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        (self.cluster_centers_, self.labels_, self.inertia_,
         self.history_, self.movement_) = best
        self.n_iter_ = len(self.movement_)
        return self

    def predict(self, X):
        return _sq_dists(np.asarray(X, dtype=np.float64), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


# ============================================================
# 2. Best K dhoondna
# ============================================================
def _elbow_k(k_values, inertias):
    """Elbow = wo point jo pehle aur aakhri point ki line se sab se door ho."""
    x = np.array(k_values, dtype=float)
    y = np.array(inertias, dtype=float)
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    dist = np.abs(y - (y[0] + (y[-1] - y[0]) * (x - x[0]) / (x[-1] - x[0] + 1e-12)))
    return int(k_values[int(dist.argmax())])


def find_optimal_k(X, k_range=range(2, 16), sample_size=5000,
                   random_state=42, plot=True, save_path=None):
    """sklearn KMeans (tez) se har K ke metrics nikalta hai. Silhouette sample par."""
    k_values = list(k_range)
    inertia, sil, db, ch = [], [], [], []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=5, random_state=random_state).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_, sample_size=min(sample_size, len(X)),
                                    random_state=random_state))
        db.append(davies_bouldin_score(X, km.labels_))
        ch.append(calinski_harabasz_score(X, km.labels_))
        print(f"  K={k:<3} inertia {inertia[-1]:.1f} | silhouette {sil[-1]:.4f} | "
              f"DB {db[-1]:.3f} | CH {ch[-1]:.0f}", flush=True)

    res = {
        "k_values": k_values, "inertia": inertia, "silhouette": sil,
        "davies_bouldin": db, "calinski_harabasz": ch,
        "elbow_k": _elbow_k(k_values, inertia),
        "best_silhouette_k": k_values[int(np.argmax(sil))],
        "best_davies_k": k_values[int(np.argmin(db))],
        "best_calinski_k": k_values[int(np.argmax(ch))],
    }
    res["recommended_k"] = res["best_silhouette_k"]
    print(f"Elbow: {res['elbow_k']} | Silhouette: {res['best_silhouette_k']} | "
          f"Davies-Bouldin: {res['best_davies_k']} | Calinski: {res['best_calinski_k']}")

    if plot:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        items = [("Inertia (elbow)", inertia, res["elbow_k"]),
                 ("Silhouette (higher better)", sil, res["best_silhouette_k"]),
                 ("Davies-Bouldin (lower better)", db, res["best_davies_k"]),
                 ("Calinski-Harabasz (higher better)", ch, res["best_calinski_k"])]
        for ax, (title, vals, best) in zip(axes.ravel(), items):
            ax.plot(k_values, vals, marker="o")
            ax.axvline(best, color="r", ls="--", label=f"K={best}")
            ax.set_title(title); ax.set_xlabel("K"); ax.grid(alpha=0.3); ax.legend()
        plt.tight_layout()
        _save_show(save_path)
    return res


# ============================================================
# 3. Evaluation
# ============================================================
def evaluate_clustering(X, labels, true_labels=None, plot_silhouette=True,
                        save_path=None, sample_size=10000, random_state=42):
    """Silhouette bade data par sample se nikalta hai (poora O(n^2) hota hai)."""
    scores = {}
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        print("Sirf 1 cluster hai, metrics nahi nikal sakte.")
        return scores

    if len(X) > sample_size:
        sel = np.random.default_rng(random_state).choice(len(X), sample_size, replace=False)
        Xs, ls = X[sel], labels[sel]
    else:
        Xs, ls = X, labels
    if len(np.unique(ls)) < 2:
        Xs, ls = X, labels

    scores["silhouette"] = silhouette_score(Xs, ls)
    scores["davies_bouldin"] = davies_bouldin_score(X, labels)
    scores["calinski_harabasz"] = calinski_harabasz_score(X, labels)
    if true_labels is not None:
        scores["ARI"] = adjusted_rand_score(true_labels, labels)
        scores["NMI"] = normalized_mutual_info_score(true_labels, labels)
    for name, val in scores.items():
        print(f"{name:>18}: {val:.4f}")
    if len(Xs) < len(X):
        print(f"(silhouette {len(Xs)} rows ke sample par nikla hai)")

    if plot_silhouette:
        vals = silhouette_samples(Xs, ls)
        fig, ax = plt.subplots(figsize=(7, 5))
        y_lower = 10
        for i, k in enumerate(np.unique(ls)):
            v = np.sort(vals[ls == k])
            ax.fill_betweenx(np.arange(y_lower, y_lower + len(v)), 0, v,
                             color=plt.cm.tab20(i % 20), alpha=0.7)
            ax.text(-0.05, y_lower + len(v) / 2, str(k))
            y_lower += len(v) + 10
        ax.axvline(scores["silhouette"], color="red", ls="--")
        ax.set_title(f"Silhouette plot (avg = {scores['silhouette']:.3f})")
        ax.set_xlabel("Silhouette coefficient"); ax.set_yticks([])
        _save_show(save_path)
    return scores


# ============================================================
# 4. Visualisation
# ============================================================
def plot_clusters(X, labels, centroids=None, title="K-Means clusters",
                  save_path=None, point_size=8):
    """2D se zyada features hon (jaise embeddings) to PCA se 2D bana deta hai."""
    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=0).fit(X)
        P = pca.transform(X)
        Cp = pca.transform(centroids) if centroids is not None else None
        xl, yl = "PCA 1", "PCA 2"
    else:
        P, Cp, xl, yl = X, centroids, "Feature 1", "Feature 2"

    plt.figure(figsize=(8, 6))
    for i, k in enumerate(np.unique(labels)):
        m = labels == k
        plt.scatter(P[m, 0], P[m, 1], s=point_size, alpha=0.6,
                    color="lightgrey" if k == -1 else plt.cm.tab20(i % 20),
                    label="noise" if k == -1 else f"Cluster {k}")
    if Cp is not None:
        plt.scatter(Cp[:, 0], Cp[:, 1], c="black", marker="X", s=180,
                    edgecolors="white", label="Centroids")
    plt.title(title); plt.xlabel(xl); plt.ylabel(yl)
    plt.grid(alpha=0.3)
    if len(np.unique(labels)) <= 20:
        plt.legend(markerscale=2, fontsize=7, ncol=2)
    _save_show(save_path)


def plot_kmeans_steps(model, X, max_panels=6, save_prefix=None):
    """KMeansScratch ke iterations dikhata hai (sirf 2D data).
    save_prefix='D:/plots/steps' do files banata hai: steps_iterations.png, steps_convergence.png"""
    assert X.shape[1] == 2, "Steps plot sirf 2D data ke liye hai"
    hist = model.history_
    idx = sorted(set(np.linspace(0, len(hist) - 1, min(max_panels, len(hist))).astype(int)))
    cols = min(3, len(idx)); rows = -(-len(idx) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        C = hist[i]
        lab = _sq_dists(X, C).argmin(1)
        ax.scatter(X[:, 0], X[:, 1], c=lab, cmap="tab10", s=15, alpha=0.6)
        ax.scatter(C[:, 0], C[:, 1], c="black", marker="X", s=150, edgecolors="white")
        ax.set_title(f"Iteration {i}"); ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    plt.tight_layout()
    _save_show(f"{save_prefix}_iterations.png" if save_prefix else None)

    plt.figure(figsize=(7, 3.5))
    plt.plot(range(1, len(model.movement_) + 1), model.movement_, marker="o")
    plt.xlabel("Iteration"); plt.ylabel("Centroid movement")
    plt.title("Convergence"); plt.grid(alpha=0.3)
    _save_show(f"{save_prefix}_convergence.png" if save_prefix else None)


# ============================================================
# Helper: cluster ko samajhna (keywords + centre ke qareeb titles)
# ============================================================
def _describe_clusters(df, top_n=5, out_csv=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    import pandas as pd

    ids = sorted(c for c in df["cluster"].unique() if c != -1)
    text = (df["title"].fillna("") + ". " + df["summary"].fillna("")).tolist()
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000, min_df=3)
    T = tfidf.fit_transform(text)
    terms = np.array(tfidf.get_feature_names_out())

    rows = []
    for c in ids:
        m = (df["cluster"] == c).values
        words = terms[np.asarray(T[m].mean(0)).ravel().argsort()[::-1][:8]]
        titles = list(df[m].nsmallest(top_n, "dist_to_center")["title"])
        print(f"\n--- Cluster {c} ({m.sum()} articles) ---")
        print("Keywords:", ", ".join(words))
        for t in titles:
            print("  •", t)
        rows.append(dict(cluster=c, articles=int(m.sum()), keywords=", ".join(words),
                         sample_titles=" || ".join(map(str, titles))))
    summary = pd.DataFrame(rows)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print("\nSaved cluster summary:", out_csv)
    return summary


# ============================================================
# 5. Embeddings par seedha KMeans (UMAP ke baghair)
# ============================================================
def cluster_text_embeddings(csv_path, emb_path, k=None, k_range=range(5, 41, 5),
                            out_path="news_articles_clustered.csv", top_n=5,
                            plot_dir=None):
    import pandas as pd
    out_path = Path(out_path)
    plot_dir = Path(plot_dir) if plot_dir else out_path.parent / "plots"

    df = pd.read_csv(csv_path)
    emb = np.load(emb_path)
    assert len(df) == len(emb), "CSV rows aur embeddings ka count match nahi karta"
    X = normalize(emb)                       # L2 normalize -> cosine jaisa behaviour

    if k is None:                            # k nahi diya to khud dhoondo
        k = find_optimal_k(X, k_range=k_range,
                           save_path=plot_dir / "optimal_k.png")["recommended_k"]
        print("Chosen K =", k)

    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    df["cluster"] = km.labels_
    df["dist_to_center"] = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)

    _describe_clusters(df, top_n, out_csv=out_path.with_name(out_path.stem + "_summary.csv"))
    evaluate_clustering(X, km.labels_, plot_silhouette=True,
                        save_path=plot_dir / "silhouette.png")
    plot_clusters(X, km.labels_, km.cluster_centers_, title=f"News clusters (K={k})",
                  save_path=plot_dir / "clusters_pca.png")
    df.to_csv(out_path, index=False)
    print("Saved:", out_path)
    return df


# ============================================================
# 6. UMAP + clustering (KMeans ya HDBSCAN)
# ============================================================
def umap_reduce(X, n_components=15, n_neighbors=30, min_dist=0.0,
                metric="cosine", random_state=42, cache_dir=None):
    """UMAP se dimensions kam karta hai. Result cache hota hai (parameters + data ke hisaab se)."""
    import umap
    cache = None
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        h = hashlib.md5(np.ascontiguousarray(X[:50]).tobytes() + str(X.shape).encode()).hexdigest()[:8]
        cache = Path(cache_dir) / (f"umap_{len(X)}_{h}_d{n_components}_nn{n_neighbors}"
                                   f"_md{min_dist}_{metric}.npy")
        if cache.exists():
            Z = np.load(cache)
            if len(Z) == len(X):
                print("Cached UMAP:", cache.name)
                return Z
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors,
                        min_dist=min_dist, metric=metric,
                        random_state=random_state, verbose=True)
    Z = reducer.fit_transform(X).astype(np.float32)
    if cache:
        np.save(cache, Z)
    return Z


def cluster_text_embeddings_umap(csv_path, emb_path, method="kmeans", k=None,
                                 k_range=range(5, 41, 5),
                                 n_components=15, n_neighbors=30, min_dist=0.0,
                                 min_cluster_size=150, min_samples=10,
                                 cache_dir=None, out_path="news_clustered_umap.csv",
                                 top_n=5, plot_dir=None):
    """
    method = "kmeans"  : har article kisi na kisi cluster mein (K khud dhoondta hai agar k=None)
    method = "hdbscan" : clusters ki ginti khud, dhundle articles ko -1 (noise)
    Clustering 15D UMAP par hoti hai, plot alag 2D UMAP se banta hai.
    """
    import pandas as pd
    out_path = Path(out_path)
    plot_dir = Path(plot_dir) if plot_dir else out_path.parent / "plots"

    df = pd.read_csv(csv_path)
    emb = np.load(emb_path)
    assert len(df) == len(emb), "CSV rows aur embeddings ka count match nahi karta"
    X = normalize(emb)

    # --- UMAP: ek clustering ke liye, ek sirf plot ke liye ---
    Z = umap_reduce(X, n_components, n_neighbors, min_dist, cache_dir=cache_dir)
    Z2 = umap_reduce(X, 2, n_neighbors, 0.1, cache_dir=cache_dir)

    # --- Clustering ---
    if method == "kmeans":
        if k is None:
            k = find_optimal_k(Z, k_range=k_range,
                               save_path=plot_dir / "optimal_k.png")["recommended_k"]
            print("Chosen K =", k)
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
    elif method == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN          # scikit-learn >= 1.3
        except ImportError:
            from hdbscan import HDBSCAN                  # pip install hdbscan
        labels = HDBSCAN(min_cluster_size=min_cluster_size,
                         min_samples=min_samples).fit_predict(Z)
        print("HDBSCAN clusters:", len(set(labels) - {-1}),
              "| noise rows:", int((labels == -1).sum()))
    else:
        raise ValueError("method 'kmeans' ya 'hdbscan' hona chahiye")

    # --- Purani clustering se compare ---
    if "cluster" in df.columns:
        old = df["cluster"].values
        df = df.rename(columns={"cluster": "cluster_old"})
        print(f"Purani clustering se ARI {adjusted_rand_score(old, labels):.3f} | "
              f"NMI {normalized_mutual_info_score(old, labels):.3f}")
    if "dist_to_center" in df.columns:
        df = df.rename(columns={"dist_to_center": "dist_to_center_old"})

    df["cluster"] = labels
    ids = [c for c in np.unique(labels) if c != -1]
    df["dist_to_center"] = np.nan                       # UMAP space mein centre se faasla
    for c in ids:
        m = labels == c
        df.loc[m, "dist_to_center"] = np.linalg.norm(Z[m] - Z[m].mean(0), axis=1)

    # --- Cluster ko samajhna ---
    _describe_clusters(df, top_n, out_csv=out_path.with_name(out_path.stem + "_summary.csv"))

    # --- Evaluation (noise ke baghair) ---
    keep = labels != -1
    print("\nOriginal embedding space (purani clustering se comparable):")
    evaluate_clustering(X[keep], labels[keep], plot_silhouette=True,
                        save_path=plot_dir / "silhouette_original_space.png")
    print("\nUMAP space (ye number hamesha zyada aata hai, purane se compare mat karein):")
    evaluate_clustering(Z[keep], labels[keep], plot_silhouette=False)

    # --- 2D plot ---
    plt.figure(figsize=(9, 7))
    for i, c in enumerate(np.unique(labels)):
        m = labels == c
        plt.scatter(Z2[m, 0], Z2[m, 1], s=3, alpha=0.5,
                    color="lightgrey" if c == -1 else plt.cm.tab20(i % 20),
                    label="noise" if c == -1 else f"Cluster {c}")
    plt.title(f"UMAP + {method} ({len(ids)} clusters)")
    plt.legend(markerscale=3, fontsize=7, ncol=2)
    _save_show(plot_dir / f"umap_clusters_{method}.png")

    df.to_csv(out_path, index=False)
    np.save(out_path.with_suffix(".umap2d.npy"), Z2)
    print("Saved:", out_path)
    return df


# ============================================================
# Demo
# ============================================================
if __name__ == "__main__":
    SHOW_PLOTS = True            # False = sirf PNG save, window nahi

    CSV = "D:/Limeox project 1/summary/news_final_with_summary.csv"
    EMB = "D:/Limeox project 1/embeddings_all-MiniLM-L6-v2_combined.npy"

    MODE = "umap"                # "umap" ya "plain" (seedha KMeans)

    if MODE == "umap":
        df = cluster_text_embeddings_umap(
            CSV, EMB,
            method="kmeans",     # ya "hdbscan"
            k=None,              # None = khud dhoondega; pata ho to number likhein, jaise 15
            k_range=range(8, 25, 2),
            cache_dir="D:/Limeox project 1/umap_cache",
            out_path="D:/Limeox project 1/news_clustered_umap.csv",
            plot_dir="D:/Limeox project 1/plots_umap",
        )
    else:
        df = cluster_text_embeddings(
            CSV, EMB, k=None,
            out_path="D:/Limeox project 1/news_clustered.csv",
            plot_dir="D:/Limeox project 1/plots",
        )