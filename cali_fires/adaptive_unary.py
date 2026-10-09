from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


@dataclass(frozen=True)
class AdaptiveUnaryConfig:
    update_interval: int = 20
    min_observations: int = 40
    model_kinds: tuple = ("random_forest", "extra_trees", "knn")
    learned_prior_weight: float = 0.80
    probability_floor: float = 1e-3
    n_estimators: int = 120
    max_depth: int | None = 12
    min_samples_leaf: int = 4
    knn_neighbors: int = 25
    knn_weights: str = "distance"
    # Optional prepared predictors, in the same row order as the active field.
    input_features: np.ndarray | None = field(default=None, repr=False, compare=False)


def make_uniform_unary(n_nodes, n_classes):
    return np.zeros((int(n_nodes), int(n_classes)), dtype=float)


def make_adaptive_model(kind, cfg, seed, n_observed):
    kind = str(kind).lower()
    if kind == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=cfg.max_depth,
            min_samples_leaf=int(cfg.min_samples_leaf),
            class_weight="balanced_subsample",
            random_state=int(seed),
            n_jobs=-1,
        )
    if kind == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=cfg.max_depth,
            min_samples_leaf=int(cfg.min_samples_leaf),
            class_weight="balanced",
            random_state=int(seed),
            n_jobs=-1,
        )
    if kind == "knn":
        return KNeighborsClassifier(
            n_neighbors=max(1, min(int(cfg.knn_neighbors), int(n_observed))),
            weights=str(cfg.knn_weights),
            metric="euclidean",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown adaptive unary model: {kind}")


def predict_all_classes(model, features, n_classes, probability_floor):
    raw = model.predict_proba(features)
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ValueError("Adaptive unary model does not expose classes_.")

    probs = np.full(
        (len(features), int(n_classes)),
        float(probability_floor),
        dtype=float,
    )
    for column, class_id in enumerate(classes):
        class_id = int(class_id)
        if 0 <= class_id < n_classes:
            probs[:, class_id] = raw[:, column]

    probs = np.clip(probs, float(probability_floor), 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def fit_adaptive_unary(coords_m, observed, y_true, n_classes, cfg, seed):
    """Fit online unary evidence from supplied predictors, or coordinates by default."""
    observed = np.asarray(observed, dtype=bool)
    features = np.asarray(
        coords_m if cfg.input_features is None else cfg.input_features, dtype=float
    )
    if features.ndim != 2 or features.shape[0] != len(y_true) or features.shape[1] == 0:
        raise ValueError("Adaptive unary inputs must contain one feature row per active building.")
    if observed.shape != (len(y_true),) or not np.isfinite(features).all():
        raise ValueError("Adaptive unary inputs must be finite and the observation mask must match the field.")
    n_observed = int(observed.sum())
    uniform_phi = make_uniform_unary(len(y_true), n_classes)

    if n_observed < int(cfg.min_observations):
        return uniform_phi, {
            "fitted": False,
            "reason": "too_few_observations",
            "n_observed": n_observed,
            "models": "",
        }

    observed_classes = np.unique(np.asarray(y_true)[observed])
    if len(observed_classes) < 2:
        return uniform_phi, {
            "fitted": False,
            "reason": "fewer_than_two_classes",
            "n_observed": n_observed,
            "models": "",
        }

    predictions = []
    fitted_models = []
    for model_index, kind in enumerate(tuple(cfg.model_kinds)):
        model = make_adaptive_model(
            kind,
            cfg,
            seed=int(seed) + 137 * model_index,
            n_observed=n_observed,
        )
        try:
            model.fit(features[observed], np.asarray(y_true)[observed])
            predictions.append(
                predict_all_classes(
                    model,
                    features,
                    n_classes=n_classes,
                    probability_floor=cfg.probability_floor,
                )
            )
            fitted_models.append(str(kind))
        except (ValueError, RuntimeError):
            continue

    if not predictions:
        return uniform_phi, {
            "fitted": False,
            "reason": "all_models_failed",
            "n_observed": n_observed,
            "models": "",
        }

    learned = np.mean(np.stack(predictions), axis=0)
    uniform = np.full_like(learned, 1.0 / n_classes)
    weight = float(np.clip(cfg.learned_prior_weight, 0.0, 1.0))
    probs = weight * learned + (1.0 - weight) * uniform
    probs = np.clip(probs, float(cfg.probability_floor), 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    return -np.log(probs), {
        "fitted": True,
        "reason": "fitted",
        "n_observed": n_observed,
        "models": ",".join(fitted_models),
    }


def should_update_adaptive_unary(n_observed, cfg):
    n_observed = int(n_observed)
    return (
        n_observed >= int(cfg.min_observations)
        and n_observed % int(cfg.update_interval) == 0
    )
