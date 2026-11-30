//! Bagging, random forest, Extra-Trees, gradient boosting, and AdaBoost ensemble methods.
//!
//! This crate provides ensemble learning algorithms that combine multiple
//! decision trees for improved accuracy and robustness:
//!
//! - [`BaggingClassifier`] / [`BaggingRegressor`] -- bootstrap aggregating with
//!   the full feature set (no random feature subsampling).
//! - [`RandomForestClassifier`] / [`RandomForestRegressor`] -- bagging with
//!   bootstrap samples and optional random feature subsets.
//! - [`ExtraTreesClassifier`] / [`ExtraTreesRegressor`] -- extremely randomized
//!   trees that use random split thresholds and train on the full dataset
//!   (no bootstrap).
//! - [`GradientBoostingClassifier`] / [`GradientBoostingRegressor`] -- sequential
//!   boosting that fits each tree to the residuals of the ensemble.
//! - [`AdaBoostClassifier`] / [`AdaBoostRegressor`] -- adaptive boosting that
//!   re-weights samples to focus on hard examples.
//!
//! # Examples
//!
//! ```
//! use ndarray::array;
//! use anofox_ml_core::{Fit, Predict};
//! use anofox_ml_ensemble::RandomForestClassifier;
//!
//! let x = array![
//!     [1.0, 0.0],
//!     [2.0, 0.0],
//!     [3.0, 0.0],
//!     [10.0, 1.0],
//!     [11.0, 1.0],
//!     [12.0, 1.0]
//! ];
//! let y = array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
//!
//! let rf = RandomForestClassifier::new(20)
//!     .with_max_depth(Some(3))
//!     .with_seed(42);
//! let fitted = Fit::fit(&rf, &x, &y).unwrap();
//!
//! let preds = fitted.predict(&x).unwrap();
//! assert!((preds[0] - 0.0_f64).abs() < 1e-10);
//! assert!((preds[5] - 1.0_f64).abs() < 1e-10);
//! ```

pub mod adaboost_classifier;
pub mod adaboost_regressor;
pub mod bagging_classifier;
mod bagging_common;
mod bagging_generic;
pub mod bagging_regressor;
pub mod calibrated_classifier;
pub mod catboost;
pub mod extra_trees_classifier;
pub mod extra_trees_regressor;
mod forest_common;
pub mod gradient_boosting_classifier;
pub mod gradient_boosting_regressor;
pub mod hist_gradient_boosting;
pub mod isolation_forest;
pub mod lgbm;
#[cfg(feature = "perpetual")]
pub mod perpetual;
pub mod random_forest_classifier;
pub mod random_forest_regressor;
pub mod random_trees_embedding;
mod serde_compat;
pub mod stacking_classifier;
pub mod stacking_regressor;
mod util;
pub mod voting_classifier;
pub mod voting_regressor;

#[cfg(feature = "perpetual")]
pub use self::perpetual::{
    FittedPerpetualClassifier, FittedPerpetualRegressor, PerpetualClassifier, PerpetualObjective,
    PerpetualParams, PerpetualRegressor,
};
pub use adaboost_classifier::{AdaBoostClassifier, FittedAdaBoostClassifier};
pub use adaboost_regressor::{AdaBoostLoss, AdaBoostRegressor, FittedAdaBoostRegressor};
pub use bagging_classifier::{BaggingClassifier, FittedBaggingClassifier};
pub use bagging_generic::{
    FittedGenericBagging, GenericBaggingClassifier, GenericBaggingRegressor,
};
pub use bagging_regressor::{BaggingRegressor, FittedBaggingRegressor};
pub use calibrated_classifier::{CalibratedClassifierCV, CalibrationMethod};
pub use catboost::{
    CatBoostAutoClassWeights, CatBoostBacktracking, CatBoostBoostingType, CatBoostBootstrap,
    CatBoostClassifier, CatBoostClassifierLoss, CatBoostEmbeddingCalcer, CatBoostEmbeddingOptions,
    CatBoostEvalSet, CatBoostGrowPolicy, CatBoostLeafEstimation, CatBoostMultiEvalSet,
    CatBoostOdType, CatBoostRegressionLoss, CatBoostRegressor, CatBoostScoreFunction,
    CatBoostShrinkMode, CatBoostTextCalcer, CatBoostTextDictionary, CatBoostTextOptions,
    CatBoostTextProcessing, FittedCatBoostClassifier, FittedCatBoostRegressor,
};
pub use extra_trees_classifier::{ExtraTreesClassifier, FittedExtraTreesClassifier};
pub use extra_trees_regressor::{ExtraTreesRegressor, FittedExtraTreesRegressor};
pub use gradient_boosting_classifier::{
    FittedGradientBoostingClassifier, GradientBoostingClassifier,
};
pub use gradient_boosting_regressor::{
    FittedGradientBoostingRegressor, GbLoss, GradientBoostingRegressor,
};
pub use hist_gradient_boosting::{
    EarlyStopping, EarlyStoppingScoring, FittedHistGradientBoostingClassifier,
    FittedHistGradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingLoss,
    HistGradientBoostingRegressor, InteractionConstraints, TestSize,
};
pub use isolation_forest::{FittedIsolationForest, IsolationForest};
pub use lgbm::{
    BinningMethod, BoostingType, CategoricalSplitParams, DartParams, FittedLgbmBooster,
    FittedLgbmClassifier, FittedLgbmRegressor, LgbmClassWeight, LgbmClassifier,
    LgbmCustomObjective, LgbmDataset, LgbmDatasetBuilder, LgbmFitOptions, LgbmFloat, LgbmObjective,
    LgbmRankingParams, LgbmRegressor,
};
pub use random_forest_classifier::{FittedRandomForestClassifier, RandomForestClassifier};
pub use random_forest_regressor::{FittedRandomForestRegressor, RandomForestRegressor};
pub use random_trees_embedding::{FittedRandomTreesEmbedding, RandomTreesEmbedding};
pub use stacking_classifier::{FittedStackingClassifier, StackingClassifier};
pub use stacking_regressor::StackingRegressor;
pub use voting_classifier::VotingClassifier;
pub use voting_regressor::VotingRegressor;
