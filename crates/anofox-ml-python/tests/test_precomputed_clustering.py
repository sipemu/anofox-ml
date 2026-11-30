import numpy as np
import pytest
from sklearn import cluster as skc
from sklearn.datasets import make_blobs
from sklearn.metrics import pairwise_distances

import anofox_ml_python as am

X, _ = make_blobs(n_samples=50, centers=3, cluster_std=0.8, random_state=11)
X = np.vstack([X, np.random.RandomState(2).uniform(X.min(0) - 3, X.max(0) + 3, (5, 2))])
D = pairwise_distances(X, metric="cityblock")


def same_partition(a, b):
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


@pytest.mark.parametrize("ms, mcs", [(5, 8), (3, 5)])
def test_hdbscan_precomputed(ms, mcs):
    ours = am.HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="precomputed").fit(D)
    ref = skc.HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="precomputed",
                      copy=True).fit(D)
    np.testing.assert_array_equal(ours.labels_, ref.labels_)


@pytest.mark.parametrize("kw", [{"cluster_method": "xi"},
                                {"cluster_method": "dbscan", "eps": 1.5}])
def test_optics_precomputed(kw):
    ours = am.OPTICS(min_samples=5, metric="precomputed", **kw).fit(D)
    ref = skc.OPTICS(min_samples=5, metric="precomputed", **kw).fit(D)
    np.testing.assert_array_equal(ours.labels_, ref.labels_)


@pytest.mark.parametrize("linkage", ["single", "complete", "average"])
def test_agglomerative_precomputed(linkage):
    ours = am.AgglomerativeClustering(3, metric="precomputed", linkage=linkage).fit(D)
    ref = skc.AgglomerativeClustering(3, metric="precomputed", linkage=linkage).fit(D)
    np.testing.assert_array_equal(ours.labels_, ref.labels_)


def test_affinity_propagation_and_spectral_precomputed():
    S = -D ** 2
    ours = am.AffinityPropagation(affinity="precomputed").fit(S)
    ref = skc.AffinityPropagation(affinity="precomputed", random_state=0).fit(S)
    assert same_partition(ours.labels_, ref.labels_)
    A = np.exp(-0.5 * D)
    ours = am.SpectralClustering(3, affinity="precomputed", random_state=0).fit(A)
    ref = skc.SpectralClustering(3, affinity="precomputed", random_state=0).fit(A)
    assert same_partition(ours.labels_, ref.labels_)


def test_precomputed_errors():
    with pytest.raises(ValueError, match="Ward"):
        am.AgglomerativeClustering(2, metric="precomputed").fit(D)
    with pytest.raises(ValueError, match="metric"):
        am.HDBSCAN(metric="cosine").fit(X)
    with pytest.raises(ValueError):
        am.HDBSCAN(metric="precomputed").fit(X)  # not square
