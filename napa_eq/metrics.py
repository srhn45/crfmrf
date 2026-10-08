import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

from inference import entropy, one_hot

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    def root_mean_squared_error(y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true, y_pred))


def ordinal_hard_metrics(y_true_eval, pred_eval):
    """
    Ordinal hard-label metrics.

    For Green/Yellow/Red encoded as 0/1/2, confusing Red with Yellow is less bad
    than confusing Red with Green.
    """
    diff = np.abs(np.asarray(pred_eval) - np.asarray(y_true_eval))
    return {
        "ordinal_mae": float(diff.mean()),
        "severe_miss_rate": float((diff >= 2).mean()),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true_eval, pred_eval, weights="quadratic")),
    }


def compute_metrics(beliefs, y_true, observed, eval_mask, coords_m, cfg, total_distance_m, current_time):
    score_mask = eval_mask & (~observed)
    # Safety check: all reported CRF/MRF accuracy-like metrics are unobserved-only.
    assert not np.any(score_mask & observed), "CRF/MRF score_mask includes observed nodes."
    pred = beliefs.argmax(axis=1)
    expected_damage = beliefs @ np.arange(beliefs.shape[1])
    expected_random = 1.0 / beliefs.shape[1]

    if score_mask.sum() == 0:
        base = {
            "unobserved_accuracy": np.nan,
            "unobserved_balanced_accuracy": np.nan,
            "accuracy_lift": np.nan,
            "ordinal_mae": np.nan,
            "severe_miss_rate": np.nan,
            "quadratic_weighted_kappa": np.nan,
            "expected_damage_mae": np.nan,
            "expected_damage_rmse": np.nan,
            "mean_expected_damage": np.nan,
            "mean_true_damage": np.nan,
            "mean_unobserved_entropy": np.nan,
            "mean_unobserved_confidence": np.nan,
        }
    else:
        y_eval = y_true[score_mask]
        pred_eval = pred[score_mask]
        acc = accuracy_score(y_eval, pred_eval)
        base = {
            "unobserved_accuracy": acc,
            "unobserved_balanced_accuracy": balanced_accuracy_score(y_eval, pred_eval),
            "accuracy_lift": acc - expected_random,
            **ordinal_hard_metrics(y_eval, pred_eval),
            "expected_damage_mae": mean_absolute_error(y_eval, expected_damage[score_mask]),
            "expected_damage_rmse": root_mean_squared_error(y_eval, expected_damage[score_mask]),
            "mean_expected_damage": float(expected_damage[score_mask].mean()),
            "mean_true_damage": float(y_eval.mean()),
            "mean_unobserved_entropy": float(entropy(beliefs[score_mask]).mean()),
            "mean_unobserved_confidence": float(beliefs[score_mask].max(axis=1).mean()),
        }

    base.update({
        "time": float(current_time),
        "observed": int(observed.sum()),
        "eval_unobserved": int(score_mask.sum()),
        "n_eval_unobserved": int(score_mask.sum()),
        "n_observed_excluded": int((eval_mask & observed).sum()),
        "total_distance_m": float(total_distance_m),
        "distance_per_observation_m": float(total_distance_m / max(observed.sum(), 1)),
    })
    return base


def summarize_history(history, run_name):
    last = history.iloc[-1]
    return pd.DataFrame([{
        "run": run_name,
        "obs": int(last["observed"]),
        "final_acc": last["unobserved_accuracy"],
        "final_bal_acc": last["unobserved_balanced_accuracy"],
        "final_lift": last["accuracy_lift"],
        "final_ordinal_mae": last["ordinal_mae"],
        "final_severe_miss_rate": last["severe_miss_rate"],
        "final_quadratic_weighted_kappa": last["quadratic_weighted_kappa"],
        "final_expected_mae": last["expected_damage_mae"],
        "final_expected_rmse": last["expected_damage_rmse"],
        "total_distance_m": last["total_distance_m"],
        "distance_per_obs_m": last["distance_per_observation_m"],
        "n_eval_unobserved": int(last.get("n_eval_unobserved", last.get("eval_unobserved", 0))),
        "n_observed_excluded": int(last.get("n_observed_excluded", last.get("observed", 0))),
        "best_acc": history["unobserved_accuracy"].max(),
    }])


def expected_calibration_error(confidence, correct, n_bins=10):
    """Top-label ECE with equally spaced confidence bins."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_id = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    return float(sum(
        (bin_id == b).mean()
        * abs(correct[bin_id == b].mean() - confidence[bin_id == b].mean())
        for b in range(n_bins)
        if (bin_id == b).any()
    ))


def posterior_calibration_metrics(probs, labels, n_bins=10):
    """Four interpretable held-out diagnostics; lower is better except AUROC."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    labels = np.asarray(labels, dtype=int)
    pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    errors = (pred != labels).astype(int)
    posterior_entropy = entropy(probs)
    entropy_error_auroc = (
        float(roc_auc_score(errors, posterior_entropy))
        if np.unique(errors).size > 1
        else np.nan
    )
    return {
        "multiclass_nll": float(-np.log(probs[np.arange(len(labels)), labels]).mean()),
        "multiclass_brier": float(np.square(probs - one_hot(labels, probs.shape[1])).sum(axis=1).mean()),
        "top_label_ece": expected_calibration_error(confidence, 1 - errors, n_bins=n_bins),
        "entropy_error_auroc": entropy_error_auroc,
    }
