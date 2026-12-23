"""Stage 5, predicting dependency from tissue expression.

Two targets are predicted from the same features, and the comparison between
them is the result. The first is the dependency of the lineage's cell lines on
a gene. The second is how much more that lineage depends on it than other
lineages do, which removes common essentiality by construction.

Tissue expression predicts the first well, because the genes a cell cannot do
without are the abundant ones, and that is what a model left alone will learn.
It is the second that a target-prioritisation pipeline needs, and the gap
between the two says how far a screen can be replaced by expression. Reporting
only the first would describe a model that recovers housekeeping genes.

Genes of one complex or pathway share both their features and their
dependencies, so a split that scatters them across folds lets the model meet a
gene's relatives in training and report a score it will not reach on genes it
has never seen the like of. Folds are therefore built from groups of
correlated genes, and a plain split is reported beside them to show the size of
that inflation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    scores: pd.DataFrame
    importances: pd.DataFrame
    predictions: pd.DataFrame
    groups: pd.Series
    log: list


def correlation_groups(profiles: pd.DataFrame, n_groups: int = 40,
                       seed: int = 0) -> pd.Series:
    """Group genes by the shape of their per-unit profile.

    Genes that rise and fall together across tumours are the ones whose
    features and dependencies are not independent, so they are the right thing
    to keep inside one fold. Ward linkage on the correlation distance gives
    compact groups without needing a pathway database.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    X = profiles.fillna(profiles.mean(axis=0)).values
    X = (X - X.mean(axis=1, keepdims=True))
    sd = X.std(axis=1, keepdims=True)
    X = X / np.where(sd > 0, sd, 1.0)
    d = pdist(X, metric="correlation")
    d = np.nan_to_num(d, nan=1.0)
    z = linkage(d, method="ward")
    return pd.Series(fcluster(z, t=n_groups, criterion="maxclust"),
                     index=profiles.index, name="group")


def build_models(seed: int = 0):
    """The models compared, from the simplest upward."""
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "mean baseline": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "gradient boosting": HistGradientBoostingRegressor(random_state=seed),
        "neural network": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800,
                         early_stopping=True, random_state=seed)),
    }


def evaluate(features: pd.DataFrame, targets: pd.DataFrame,
             groups: pd.Series, n_splits: int = 5, seed: int = 0) -> PredictionResult:
    """Cross-validate every model on every target, grouped and ungrouped."""
    from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
    from sklearn.metrics import mean_absolute_error, r2_score

    log, rows, preds, imps = [], [], {}, []
    X = features.values
    for target_name in targets.columns:
        y = targets[target_name].values
        ok = ~np.isnan(y)
        log.append(f"{target_name}: {int(ok.sum())} genes with a value")
        for split_name, cv, g in (("grouped", GroupKFold(n_splits=n_splits), groups[ok].values),
                                  ("plain", KFold(n_splits=n_splits, shuffle=True,
                                                  random_state=seed), None)):
            for model_name, model in build_models(seed).items():
                p = cross_val_predict(model, X[ok], y[ok], cv=cv, groups=g)
                rows.append({"target": target_name, "split": split_name,
                             "model": model_name,
                             "r2": r2_score(y[ok], p),
                             "mae": mean_absolute_error(y[ok], p),
                             "pearson_r": float(np.corrcoef(y[ok], p)[0, 1])})
                if split_name == "grouped" and model_name == "gradient boosting":
                    preds[target_name] = pd.Series(p, index=features.index[ok])
        # permutation importance of the boosted model, fitted on everything
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance
        m = HistGradientBoostingRegressor(random_state=seed).fit(X[ok], y[ok])
        pi = permutation_importance(m, X[ok], y[ok], n_repeats=10, random_state=seed)
        imps.append(pd.DataFrame({"target": target_name,
                                  "feature": features.columns,
                                  "importance": pi.importances_mean,
                                  "sd": pi.importances_std}))
    return PredictionResult(scores=pd.DataFrame(rows),
                            importances=pd.concat(imps, ignore_index=True),
                            predictions=pd.DataFrame(preds),
                            groups=groups, log=log)
