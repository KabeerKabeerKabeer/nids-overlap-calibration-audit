"""Unified Model Factory (LR, RF100, HGB, LGBM) & Operational Profiler for v2."""
from __future__ import annotations

import time
import numpy as np
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier


def build_estimator(
    model_name: str,
    features: list[str],
    cat_features: list[str],
    seed: int,
    jobs: int = 4,
    multiclass: bool = False,
) -> Pipeline:
    cats = [c for c in cat_features if c in features]
    nums = [c for c in features if c not in cats]

    transformers = []
    if nums:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                nums,
            )
        )
    if cats:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=64)),
                    ]
                ),
                cats,
            )
        )
    prep = ColumnTransformer(transformers, sparse_threshold=0)

    if model_name == "LR":
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, class_weight="balanced", random_state=seed)
    elif model_name == "RF":
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=jobs,
            random_state=seed,
        )
    elif model_name == "HGB":
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            max_depth=6,
            l2_regularization=1.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=seed,
        )
    elif model_name == "LGBM":
        clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=8,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=jobs,
            random_state=seed,
            verbose=-1,
        )
    elif model_name == "MLP":
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-3,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            n_iter_no_change=6,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline([("preprocess", prep), ("classifier", clf)])


def calibrate_benign_threshold(benign_scores: np.ndarray, alpha: float = 0.01) -> float:
    scores = np.asarray(benign_scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Finite benign calibration scores required")
    allowed = int(np.floor(alpha * len(scores)))
    return float(np.sort(scores)[max(0, len(scores) - allowed - 1)])


def profile_predict_proba(pipe: Pipeline, X) -> tuple[np.ndarray, dict[str, float]]:
    t0 = time.perf_counter()
    proba = pipe.predict_proba(X)
    elapsed = time.perf_counter() - t0
    n = len(X)
    rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    return proba, dict(
        predict_seconds=float(elapsed),
        latency_ms_per_1k=float(1000.0 * elapsed / max(1, n / 1000.0)),
        throughput_flows_per_sec=float(n / max(elapsed, 1e-9)),
        rss_mb=float(rss_mb),
    )
