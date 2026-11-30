//! Clustering algorithms: K-Means and DBSCAN.
//!
//! This crate provides unsupervised clustering methods for grouping data points:
//!
//! - [`KMeans`] -- Lloyd's algorithm with k-means++ initialization.
//! - [`Dbscan`] -- density-based spatial clustering of applications with noise.
//!
//! Both implement [`FitUnsupervised`](anofox_ml_core::FitUnsupervised) and
//! [`Predict`](anofox_ml_core::Predict), so the fitted model can assign cluster
//! labels to new data points.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use anofox_ml_core::{FitUnsupervised, Predict};
//! use anofox_ml_cluster::KMeans;
//!
//! let x = array![
//!     [0.0, 0.0],
//!     [1.0, 0.0],
//!     [0.0, 1.0],
//!     [10.0, 10.0],
//!     [11.0, 10.0],
//!     [10.0, 11.0]
//! ];
//!
//! let kmeans = KMeans::new(2).with_seed(42);
//! let fitted = FitUnsupervised::<f64>::fit(&kmeans, &x).unwrap();
//!
//! // Points in the same group get the same label
//! let labels = fitted.labels();
//! assert_eq!(labels[0] as usize, labels[1] as usize);
//! assert_eq!(labels[3] as usize, labels[4] as usize);
//! assert_ne!(labels[0] as usize, labels[3] as usize);
//! ```

use ndarray::ArrayView2;
pub mod affinity_propagation;
pub mod agglomerative;
pub mod bgmm;
pub mod bicluster;
pub mod birch;
pub mod bisecting_kmeans;
pub mod dbscan;
pub mod gmm;
pub mod hdbscan;
pub mod kmeans;
pub mod mean_shift;
pub mod mini_batch_kmeans;
mod mixture;
pub mod optics;
pub mod spectral;
mod util;

pub use affinity_propagation::{AffinityPropagation, ApAffinity, FittedAffinityPropagation};
pub use agglomerative::{
    AgglomerativeClustering, FeatureAgglomeration, FittedAgglomerativeClustering,
    FittedFeatureAgglomeration, Linkage,
};
pub use bgmm::{BayesianGaussianMixture, FittedBayesianGaussianMixture};
pub use bicluster::{
    BiclusterMethod, FittedSpectralBiclustering, FittedSpectralCoclustering, SpectralBiclustering,
    SpectralCoclustering,
};
pub use birch::{Birch, FittedBirch};
pub use bisecting_kmeans::{
    BisectingInit, BisectingKMeans, BisectingStrategy, FittedBisectingKMeans,
};
pub use dbscan::{Dbscan, FittedDbscan};
pub use gmm::{CovarianceType, FittedGaussianMixture, GaussianMixture, MixtureInit};
pub use hdbscan::{ClusterSelectionMethod, FittedHdbscan, Hdbscan};
pub use kmeans::{FittedKMeans, KMeans, KMeansInit};
pub use mean_shift::{estimate_bandwidth, FittedMeanShift, MeanShift};
pub use mini_batch_kmeans::{FittedMiniBatchKMeans, MiniBatchInit, MiniBatchKMeans};
pub use optics::{FittedOptics, Optics, OpticsClusterMethod};
pub use spectral::{Affinity, FittedSpectralClustering, SpectralClustering};

/// Return `x` in standard (C-contiguous, row-major) layout.
///
/// Borrowed (zero-copy) when `x` already is standard layout; otherwise a
/// row-major copy is made once. Used at estimator entry points so that
/// `row(i).as_slice()` fast paths never panic on Fortran-order or
/// transposed input (issue #42).
pub(crate) fn standard_layout<F: Clone>(
    x: ArrayView2<'_, F>,
) -> ndarray::CowArray<'_, F, ndarray::Ix2> {
    if x.is_standard_layout() {
        x.into()
    } else {
        x.as_standard_layout().into_owned().into()
    }
}
