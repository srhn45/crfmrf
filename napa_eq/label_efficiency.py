"""Paired DNN training fractions and CRF label-efficiency reporting."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from experiments import trial_seed


def make_label_efficiency_splits(y_true, cfg, n_runs):
    """Reserve 20% for testing; nest 20/40/60/80% training sets per trial."""
    y_true = np.asarray(y_true)
    n = len(y_true)
    fractions = (0.20, 0.40, 0.60, 0.80)
    training = {fraction: [] for fraction in fractions}
    evaluation = []
    for run_id in range(n_runs):
        pool = np.arange(n)
        for fraction in reversed(fractions):
            size = int(np.floor(n * fraction))
            splitter = StratifiedShuffleSplit(
                n_splits=1, train_size=size, random_state=trial_seed(cfg, run_id)
            )
            selected, _ = next(splitter.split(np.zeros(len(pool)), y_true[pool]))
            pool = pool[selected]
            mask = np.zeros(n, dtype=bool)
            mask[pool] = True
            training[fraction].append(mask)
            if fraction == 0.80:
                evaluation.append(~mask)
    return {"training_masks": training, "evaluation_masks": evaluation}


def label_efficiency_table(dnn_raw, crf_raw):
    """Report paired test performance and unique training-plus-inspection labels."""
    rows = []
    reference = dnn_raw[np.isclose(dnn_raw.train_frac, .80)].sort_values("run_id")
    if reference.empty or reference.run_id.duplicated().any():
        raise ValueError("Exactly one DNN80 result is required per trial.")

    def append(trials, method, metric_columns, count_column):
        trials = trials.sort_values("run_id")
        if (trials.run_id.duplicated().any()
                or not np.array_equal(trials.run_id, reference.run_id)
                or not np.array_equal(trials.n_eval_unobserved, reference.n_eval_unobserved)
                or not np.array_equal(trials.evaluation_id, reference.evaluation_id)
                or not trials.evaluation_protocol.eq("fixed_test").all()):
            raise ValueError("Label-efficiency rows require paired trials on a fixed test set.")
        counts = trials[count_column].to_numpy(dtype=int)
        totals = trials.n_total_buildings.to_numpy(dtype=int)
        if np.any(counts > totals) or np.any(counts < 0):
            raise ValueError("Label counts must be between zero and the dataset size.")
        if np.unique(counts).size != 1 or np.unique(totals).size != 1:
            raise ValueError("Label counts must agree across trials within each method.")
        row = {"Method": method, "Total labels, n (%)": f"{counts[0]:,} ({100 * counts[0] / totals[0]:.1f}%)"}
        for title, column in metric_columns.items():
            values = trials[column]
            row[title] = (f"{values.mean():.3f} ± {values.std():.3f}"
                          if len(values) > 1 else f"{values.mean():.3f}")
        rows.append(row)

    for fraction, trials in dnn_raw.groupby("train_frac", sort=True):
        append(trials, f"DNN{100 * fraction:.0f}", {
            "Test accuracy ↑": "unobserved_accuracy",
            "QWK ↑": "quadratic_weighted_kappa",
            "Ordinal MAE ↓": "ordinal_mae",
        }, "n_train")
    if not crf_raw.prior.eq("dnn20").all():
        raise ValueError("The CRF efficiency comparison requires the DNN20 prior.")
    if not np.array_equal(crf_raw.n_total_labels, crf_raw.n_prior_train + crf_raw.obs):
        raise ValueError("CRF label counts must include pretraining and inspections.")
    dnn20 = dnn_raw[np.isclose(dnn_raw.train_frac, .20)].sort_values("run_id")
    if not np.array_equal(crf_raw.sort_values("run_id").initial_training_id, dnn20.initial_training_id):
        raise ValueError("DNN20 and DNN20-CRF must share exactly the same pretraining buildings.")
    append(crf_raw, "DNN20-CRF + entropy reduction", {
        "Test accuracy ↑": "final_acc",
        "QWK ↑": "final_quadratic_weighted_kappa",
        "Ordinal MAE ↓": "final_ordinal_mae",
    }, "n_total_labels")
    return pd.DataFrame(rows).set_index("Method")
