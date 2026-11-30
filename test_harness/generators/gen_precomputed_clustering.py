"""Golden data for the precomputed-distance clusterers (#276, scikit-learn
1.8.0) on non-Euclidean (cityblock) distances: HDBSCAN (labels and
probabilities from sklearn's brute pipeline with a stable MST-edge sort, as
gen_hdbscan.py), OPTICS (ordering, reachability, core distances, labels) and
AgglomerativeClustering (children, distances, labels). AffinityPropagation
and SpectralClustering get partition-level references (`labels`): their
Rust paths share the Euclidean / RBF code, whose draws are not numpy's."""

import json
import os
import warnings

import numpy as np
from sklearn.cluster import (
    HDBSCAN,
    OPTICS,
    AffinityPropagation,
    AgglomerativeClustering,
    SpectralClustering,
)
from sklearn.cluster._hdbscan._linkage import make_single_linkage, mst_from_mutual_reachability
from sklearn.cluster._hdbscan._reachability import mutual_reachability_graph
from sklearn.cluster._hdbscan._tree import tree_to_labels
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances


def _hdbscan_stable(D, min_samples, min_cluster_size):
    mr = mutual_reachability_graph(D.copy(), min_samples=min_samples)
    mst = mst_from_mutual_reachability(mr)
    mst = mst[np.argsort(mst["distance"], kind="stable")]
    return tree_to_labels(make_single_linkage(mst), min_cluster_size, "eom", False)


def generate():
    rng = np.random.RandomState(7)
    X, _ = make_blobs(n_samples=60, centers=3, cluster_std=0.7, random_state=3)
    X = np.vstack([X, rng.uniform(X.min(0) - 3, X.max(0) + 3, size=(6, 2))])
    D = pairwise_distances(X, metric="cityblock")
    out = {"X": X.tolist(), "D": D.tolist()}

    hd = []
    for ms, mcs in [(5, 8), (3, 5)]:
        labels, probs = _hdbscan_stable(D, ms, mcs)
        public = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="precomputed",
                         copy=True).fit(D)
        hd.append({"min_samples": ms, "min_cluster_size": mcs, "labels": labels.tolist(),
                   "probabilities": probs.tolist(), "labels_public": public.labels_.tolist()})
    out["hdbscan"] = hd

    op = []
    for ms, kw in [(5, {"cluster_method": "xi", "xi": 0.05}),
                   (4, {"cluster_method": "dbscan", "eps": 1.5})]:
        m = OPTICS(min_samples=ms, metric="precomputed", **kw).fit(D)
        op.append({"min_samples": ms, **kw, "ordering": m.ordering_.tolist(),
                   "reachability": [None if np.isinf(v) else v for v in m.reachability_],
                   "core_distances": m.core_distances_.tolist(), "labels": m.labels_.tolist()})
    out["optics"] = op

    ag = []
    for linkage, kw in [("single", {"n_clusters": 3}), ("complete", {"n_clusters": 3}),
                        ("average", {"n_clusters": None, "distance_threshold": 6.0})]:
        m = AgglomerativeClustering(metric="precomputed", linkage=linkage,
                                    compute_distances=True, **kw).fit(D)
        ag.append({"linkage": linkage, **kw, "children": m.children_.tolist(),
                   "distances": m.distances_.tolist(), "labels": m.labels_.tolist()})
    out["agglomerative"] = ag

    S = -D ** 2
    ap = AffinityPropagation(affinity="precomputed", random_state=0).fit(S)
    out["affinity_propagation"] = {"labels": ap.labels_.tolist(),
                                   "centers": ap.cluster_centers_indices_.tolist()}

    A = np.exp(-0.5 * D)
    sc = SpectralClustering(3, affinity="precomputed", random_state=0).fit(A)
    out["spectral"] = {"labels": sc.labels_.tolist()}
    return out


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    path = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "anofox-ml", "tests",
                        "golden_data", "precomputed_clustering.json")
    with open(path, "w") as f:
        json.dump(generate(), f, indent=2)
    print(f"wrote {path}")
