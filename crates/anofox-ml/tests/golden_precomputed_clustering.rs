//! Precomputed distances / affinities for the clusterers (#276) against
//! scikit-learn 1.8.0 (`test_harness/generators/gen_precomputed_clustering.py`)
//! on a cityblock distance matrix: HDBSCAN, OPTICS and
//! AgglomerativeClustering exactly; AffinityPropagation and
//! SpectralClustering by partition (their draws are not numpy's). Each
//! precomputed path also reproduces the Euclidean / RBF path on the
//! equivalent matrix.

mod common;

use anofox_ml::cluster::{
    Affinity, AffinityPropagation, AgglomerativeClustering, ApAffinity, Hdbscan, Linkage, Optics,
    OpticsClusterMethod, SpectralClustering,
};
use anofox_ml_core::FitUnsupervised;
use anofox_ml_neighbors::DistanceMetric;
use common::json_to_array2;
use ndarray::{Array1, Array2};
use serde_json::Value;
use std::collections::BTreeMap;

fn golden() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden_data/precomputed_clustering.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn as_ints(a: &Array1<f64>) -> Vec<i64> {
    a.iter().map(|&v| v as i64).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10 * (1.0 + b.abs())
}

/// Same partition up to relabelling (noise `-1` kept as its own label).
fn same_partition(a: &[i64], b: &[i64]) -> bool {
    let mut ab: BTreeMap<i64, i64> = BTreeMap::new();
    let mut ba: BTreeMap<i64, i64> = BTreeMap::new();
    a.iter()
        .zip(b)
        .all(|(&x, &y)| *ab.entry(x).or_insert(y) == y && *ba.entry(y).or_insert(x) == x)
}

fn sq_euclid(x: &Array2<f64>) -> Array2<f64> {
    let n = x.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| {
        x.row(i)
            .iter()
            .zip(x.row(j))
            .map(|(a, b)| (a - b) * (a - b))
            .sum()
    })
}

#[test]
fn hdbscan_precomputed_matches_sklearn() {
    let g = golden();
    let d = json_to_array2(&g["D"]);
    for c in g["hdbscan"].as_array().unwrap() {
        let fit = Hdbscan::new(
            c["min_samples"].as_u64().unwrap() as usize,
            c["min_cluster_size"].as_u64().unwrap() as usize,
        )
        .with_metric(DistanceMetric::Precomputed)
        .fit(&d)
        .unwrap();
        assert_eq!(as_ints(&fit.labels), ints(&c["labels"]), "{c}");
        for (a, b) in fit
            .probabilities
            .iter()
            .zip(c["probabilities"].as_array().unwrap())
        {
            assert!(close(*a, b.as_f64().unwrap()), "probability {a} vs {b}");
        }
    }
}

#[test]
fn optics_precomputed_matches_sklearn() {
    let g = golden();
    let d = json_to_array2(&g["D"]);
    for c in g["optics"].as_array().unwrap() {
        let ms = c["min_samples"].as_u64().unwrap() as usize;
        let est = match c["cluster_method"].as_str().unwrap() {
            "xi" => Optics::xi(ms, c["xi"].as_f64().unwrap()),
            _ => Optics::new(ms, c["eps"].as_f64().unwrap()),
        }
        .with_metric(DistanceMetric::Precomputed);
        let fit = est.fit(&d).unwrap();
        let ordering: Vec<usize> = ints(&c["ordering"]).iter().map(|&v| v as usize).collect();
        assert_eq!(fit.ordering, ordering, "{}", c["cluster_method"]);
        for (a, b) in fit
            .reachability
            .iter()
            .zip(c["reachability"].as_array().unwrap())
        {
            match b.as_f64() {
                Some(b) => assert!(close(*a, b), "reachability {a} vs {b}"),
                None => assert!(a.is_infinite()),
            }
        }
        for (a, b) in fit
            .core_distances
            .iter()
            .zip(c["core_distances"].as_array().unwrap())
        {
            assert!(close(*a, b.as_f64().unwrap()));
        }
        assert_eq!(
            as_ints(&fit.labels),
            ints(&c["labels"]),
            "{}",
            c["cluster_method"]
        );
    }
}

#[test]
fn agglomerative_precomputed_matches_sklearn() {
    let g = golden();
    let d = json_to_array2(&g["D"]);
    for c in g["agglomerative"].as_array().unwrap() {
        let linkage = match c["linkage"].as_str().unwrap() {
            "single" => Linkage::Single,
            "complete" => Linkage::Complete,
            _ => Linkage::Average,
        };
        let fit = AgglomerativeClustering::new(c["n_clusters"].as_u64().unwrap_or(2) as usize)
            .with_linkage(linkage)
            .with_distance_threshold(c["distance_threshold"].as_f64())
            .with_metric(DistanceMetric::Precomputed)
            .fit(&d)
            .unwrap();
        let children: Vec<[usize; 2]> = c["children"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                [
                    p[0].as_u64().unwrap() as usize,
                    p[1].as_u64().unwrap() as usize,
                ]
            })
            .collect();
        assert_eq!(fit.children, children, "{}", c["linkage"]);
        for (a, b) in fit.distances.iter().zip(c["distances"].as_array().unwrap()) {
            assert!(close(*a, b.as_f64().unwrap()));
        }
        assert_eq!(as_ints(&fit.labels), ints(&c["labels"]), "{}", c["linkage"]);
    }
}

#[test]
fn affinity_propagation_and_spectral_precomputed_partitions() {
    let g = golden();
    let d = json_to_array2(&g["D"]);
    let ap = AffinityPropagation::new()
        .with_damping(0.5)
        .with_affinity(ApAffinity::Precomputed)
        .fit(&d.mapv(|v| -v * v))
        .unwrap();
    let want = ints(&g["affinity_propagation"]["labels"]);
    assert!(same_partition(&as_ints(&ap.labels), &want));
    let centers: Vec<usize> = ints(&g["affinity_propagation"]["centers"])
        .iter()
        .map(|&v| v as usize)
        .collect();
    assert_eq!(ap.cluster_centers_indices, centers);

    let sc = SpectralClustering::new(3)
        .with_affinity(Affinity::Precomputed)
        .fit(&d.mapv(|v| (-0.5 * v).exp()))
        .unwrap();
    assert!(same_partition(
        &as_ints(&sc.labels),
        &ints(&g["spectral"]["labels"])
    ));
}

#[test]
fn precomputed_reproduces_the_euclidean_paths() {
    let x = json_to_array2(&golden()["X"]);
    let sq = sq_euclid(&x);
    let d = sq.mapv(f64::sqrt);

    let a = Hdbscan::new(5, 8).fit(&x).unwrap();
    let b = Hdbscan::new(5, 8)
        .with_metric(DistanceMetric::Precomputed)
        .fit(&d)
        .unwrap();
    assert_eq!(a.labels, b.labels);

    let a = Optics::xi(5, 0.05).fit(&x).unwrap();
    let b = Optics::xi(5, 0.05)
        .with_metric(DistanceMetric::Precomputed)
        .fit(&d)
        .unwrap();
    assert_eq!(a.ordering, b.ordering);
    assert_eq!(a.labels, b.labels);

    for linkage in [Linkage::Single, Linkage::Complete, Linkage::Average] {
        let est = AgglomerativeClustering::new(3).with_linkage(linkage);
        let a = est.fit(&x).unwrap();
        let b = est
            .with_metric(DistanceMetric::Precomputed)
            .fit(&d)
            .unwrap();
        // Same merges; sklearn's own single linkage leaves each pair unordered,
        // scipy's (the precomputed path) orders it.
        let sorted = |c: &[[usize; 2]]| -> Vec<[usize; 2]> {
            c.iter().map(|&[p, q]| [p.min(q), p.max(q)]).collect()
        };
        assert_eq!(sorted(&a.children), sorted(&b.children), "{linkage:?}");
        assert_eq!(a.labels, b.labels, "{linkage:?}");
    }

    let est = AffinityPropagation::new().with_damping(0.5);
    let a = est.fit(&x).unwrap();
    let b = est
        .with_affinity(ApAffinity::Precomputed)
        .fit(&sq.mapv(|v| -v))
        .unwrap();
    assert_eq!(a.labels, b.labels);
    assert_eq!(a.cluster_centers_indices, b.cluster_centers_indices);

    let a = SpectralClustering::new(3)
        .with_affinity(Affinity::Rbf(0.5))
        .fit(&x)
        .unwrap();
    let b = SpectralClustering::new(3)
        .with_affinity(Affinity::Precomputed)
        .fit(&sq.mapv(|v| (-0.5 * v).exp()))
        .unwrap();
    assert_eq!(a.labels, b.labels);
}

#[test]
fn precomputed_errors() {
    let rect = Array2::<f64>::zeros((3, 2));
    let pre = DistanceMetric::Precomputed;
    assert!(Hdbscan::new(2, 2).with_metric(pre).fit(&rect).is_err());
    assert!(Optics::xi(2, 0.05).with_metric(pre).fit(&rect).is_err());
    assert!(AgglomerativeClustering::new(2)
        .with_linkage(Linkage::Average)
        .with_metric(pre)
        .fit(&rect)
        .is_err());
    assert!(AffinityPropagation::new()
        .with_affinity(ApAffinity::Precomputed)
        .fit(&rect)
        .is_err());
    assert!(SpectralClustering::new(2)
        .with_affinity(Affinity::Precomputed)
        .fit(&rect)
        .is_err());

    // HDBSCAN needs a symmetric matrix; Ward needs Euclidean distances.
    let asym = ndarray::array![[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [5.0, 1.0, 0.0]];
    assert!(Hdbscan::new(2, 2).with_metric(pre).fit(&asym).is_err());
    let sym = ndarray::array![[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]];
    assert!(AgglomerativeClustering::new(2)
        .with_metric(pre)
        .fit(&sym)
        .is_err());
    // NaN is rejected; HDBSCAN reads inf as a missing distance.
    let mut nan = sym.clone();
    nan[[0, 2]] = f64::NAN;
    nan[[2, 0]] = f64::NAN;
    assert!(Hdbscan::new(2, 2).with_metric(pre).fit(&nan).is_err());
    let mut inf = sym.clone();
    inf[[0, 2]] = f64::INFINITY;
    inf[[2, 0]] = f64::INFINITY;
    assert!(Hdbscan::new(2, 2).with_metric(pre).fit(&inf).is_ok());
}
