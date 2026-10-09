from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from checkpoints import TrialCheckpoints, fingerprint
from helpers import method_label
from metrics import summarize_history
from simulation import collect_diagnostics, run_sampling_simulation
from utils import (
    build_radius_graph,
    connected_component_sizes,
    evaluate_prob_predictions,
    make_pairwise_psi,
    make_stratified_train_mask,
    predict_damage_mlp,
    train_damage_mlp,
)


def prepare_acquisition_features(values):
    """Median-impute and standardize label-free clustering features."""
    matrix = np.asarray(values, dtype=float)
    finite = np.where(np.isfinite(matrix), matrix, np.nan)
    medians = np.nanmedian(finite, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    missing = ~np.isfinite(matrix)
    if missing.any():
        matrix = matrix.copy()
        matrix[missing] = medians[np.where(missing)[1]]
    center = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return (matrix - center) / scale


@dataclass
class ExperimentConfig:
    seed: int = 7

    radius_m: float = 100.0
    beta: float = 2.0

    mf_max_iter: int = 20
    mf_min_iter: int = 3
    mf_eps: float = 1e-4
    clamp_value: float = 1e6

    # Lambda interpolates between confidence weighting (0) and no weighting (1).
    unobserved_message_weight: float = 0.50

    grid_size_m: float = 300.0
    candidate_radius_m: float = 2500.0
    separation_radius_m: float = 1500.0

    acquisition: str = "entropy_change"
    acquisition_expectation: str = "posterior"
    local_hops: int = 3
    lookahead_hops: int = 3
    lookahead_iter: int = 5

    n_agents: int = 3
    agent_speed_m_per_step: float = 50.0
    route_batch_size: int = 5
    abmal_candidate_batch_size: int = 30
    external_acquisition_pool_size: int | None = None
    max_exact_route_batch: int = 7
    total_observation_budget: int = 500

    dnn_epochs: int = 120
    dnn_hidden_dims: tuple = (64, 32)
    dnn_dropout: float = 0.10
    dnn_temperature: float = 2.0
    dnn_lr: float = 1e-3
    dnn_weight_decay: float = 1e-4
    dnn_batch_size: int = 128


def trial_seed(cfg, run_id):
    return cfg.seed + 1000 * int(run_id) + 2027


def make_trial_pretrain_mask(y, cfg, run_id, train_frac=0.20):
    return make_stratified_train_mask(y, train_frac, trial_seed(cfg, run_id))


def temperature_scale_probabilities(probs, temperature=1.0):
    """Apply temperature scaling to class probabilities."""
    logits = np.log(np.clip(np.asarray(probs, dtype=float), 1e-8, 1.0))
    logits /= max(float(temperature), 1e-8)
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / np.maximum(scaled.sum(axis=1, keepdims=True), 1e-12)


class CRFProblemFactory:
    """Build uniform- and DNN-prior CRF fields while caching fitted DNN priors."""

    def __init__(self, y_true, coords_m, features, n_classes):
        self.y_true = np.asarray(y_true)
        self.coords_m = np.asarray(coords_m)
        self.features = np.asarray(features)
        self.acquisition_features = prepare_acquisition_features(features)
        self.n_classes = int(n_classes)
        self._dnn_cache = {}

    @staticmethod
    def _cache_key(pretrain_mask, seed, cfg):
        return (
            tuple(np.flatnonzero(pretrain_mask).astype(int)),
            int(seed),
            tuple(cfg.dnn_hidden_dims),
            float(cfg.dnn_dropout),
            int(cfg.dnn_epochs),
            float(cfg.dnn_lr),
            float(cfg.dnn_weight_decay),
            int(cfg.dnn_batch_size),
        )

    def make(self, prior_kind, seed, cfg, pretrain_mask=None):
        if pretrain_mask is None:
            pretrain_mask = np.zeros(len(self.y_true), dtype=bool)

        if prior_kind in {"uniform", "adaptive"}:
            active = np.ones(len(self.y_true), dtype=bool)
            base_phi = np.zeros((active.sum(), self.n_classes), dtype=float)
            prior_info = {
                "prior": prior_kind,
                "n_prior_train": 0,
                "dnn_temperature": np.nan,
            }
        elif prior_kind == "dnn20":
            active = ~pretrain_mask
            key = self._cache_key(pretrain_mask, seed, cfg)
            if key not in self._dnn_cache:
                model, imputer, scaler = train_damage_mlp(
                    self.features,
                    self.y_true,
                    pretrain_mask,
                    cfg,
                    seed=seed,
                )
                self._dnn_cache[key] = predict_damage_mlp(
                    model, self.features, imputer, scaler
                )

            probs_all = temperature_scale_probabilities(
                self._dnn_cache[key], cfg.dnn_temperature
            )
            dnn_eval = evaluate_prob_predictions(
                probs_all,
                self.y_true,
                np.ones(len(self.y_true), dtype=bool),
                observed_mask=pretrain_mask,
            )
            base_phi = -np.log(np.clip(probs_all[active], 1e-8, 1.0))
            prior_info = {
                "prior": "dnn20",
                "n_prior_train": int(pretrain_mask.sum()),
                "dnn_temperature": float(cfg.dnn_temperature),
                **{f"dnn20_active_{key}": value for key, value in dnn_eval.items()},
            }
        else:
            raise ValueError(
                "prior_kind must be 'uniform', 'adaptive', or 'dnn20'."
            )

        y_sub = self.y_true[active]
        coords_sub = self.coords_m[active]
        graph = build_radius_graph(coords_sub, cfg.radius_m)
        eligible = np.ones(len(y_sub), dtype=bool)

        prior_info.update({
            "n_removed_pretrain_nodes": int((~active).sum()),
            "n_crf_nodes": int(len(y_sub)),
            "graph_edges": int(len(graph["edge_i"])),
        })

        return {
            "base_phi": base_phi,
            "pairwise_psi": make_pairwise_psi(self.n_classes),
            "y_true": y_sub,
            "coords_m": coords_sub,
            "acquisition_features": self.acquisition_features[active],
            "graph": graph,
            "edge_w": np.ones(len(graph["edge_i"]), dtype=float),
            "eligible_mask": eligible,
            "eval_mask": eligible.copy(),
            "global_idx": np.flatnonzero(active),
            "pretrain_global_idx": np.flatnonzero(~active),
            "prior_info": prior_info,
        }


def run_dnn_baselines(
    features,
    y_true,
    cfg,
    train_fracs=(0.20, 0.40, 0.60, 0.80),
    n_runs=30,
    verbose=False,
    checkpoint_dir=None,
    resume=True,
    split_plan=None,
):
    """Train DNNs and evaluate on non-training nodes or a shared test split."""
    rows = []
    for train_frac in train_fracs:
        checkpoints = TrialCheckpoints(
            checkpoint_dir, f"dnn_baseline_{train_frac:.6f}",
            dict(features=np.asarray(features), labels=np.asarray(y_true), cfg=cfg,
                 train_frac=train_frac, fixed_test=split_plan is not None),
            source_files=("experiments.py", "utils.py", "metrics.py", "inference.py", "checkpoints.py"),
        )
        for run_id in range(n_runs):
            if split_plan is not None:
                seed = trial_seed(cfg, run_id)
                train_mask = split_plan["training_masks"][train_frac][run_id]
            elif np.isclose(train_frac, 0.20):
                seed = trial_seed(cfg, run_id)
                train_mask = make_trial_pretrain_mask(
                    y_true, cfg, run_id, train_frac=0.20
                )
            else:
                seed = cfg.seed + 10_000 * run_id + int(train_frac * 100)
                train_mask = make_stratified_train_mask(y_true, train_frac, seed)

            eval_mask = (split_plan["evaluation_masks"][run_id] if split_plan is not None
                         else ~train_mask)
            if np.any(train_mask & eval_mask):
                raise ValueError("DNN training and evaluation masks must be disjoint.")
            identity = dict(seed=seed, train_mask=train_mask, eval_mask=eval_mask)
            cached = checkpoints.load(run_id, identity) if resume else None
            if cached is not None:
                rows.append(cached[1])
                if verbose:
                    print(f"DNN {train_frac:.0%} | {run_id + 1}/{n_runs} cached", flush=True)
                continue

            model, imputer, scaler = train_damage_mlp(
                features, y_true, train_mask, cfg, seed=seed
            )
            probs = predict_damage_mlp(model, features, imputer, scaler)
            stats = evaluate_prob_predictions(
                probs,
                y_true,
                eval_mask,
                observed_mask=train_mask,
            )
            stats.update({
                "train_frac": float(train_frac),
                "run_id": run_id,
                "split_seed": seed,
                "n_train": int(train_mask.sum()),
                "n_total_buildings": len(y_true),
                "n_total_labels": int(train_mask.sum()),
                "n_online_labels": 0,
                "evaluation_protocol": "fixed_test" if split_plan is not None else "unobserved_field",
                "evaluation_id": fingerprint(eval_mask),
                "initial_training_id": fingerprint(train_mask),
            })
            rows.append(stats)
            checkpoints.save(run_id, identity, pd.DataFrame([stats]), stats)

            if verbose:
                print(
                    f"DNN {train_frac:.0%} | run {run_id + 1}/{n_runs} | "
                    f"accuracy={stats['unobserved_accuracy']:.3f}"
                )

    raw = pd.DataFrame(rows)
    summary = raw.groupby("train_frac", as_index=False).agg(
        n_runs=("run_id", "nunique"),
        n_trials=("run_id", "count"),
        unobserved_accuracy_mean=("unobserved_accuracy", "mean"),
        unobserved_accuracy_std=("unobserved_accuracy", "std"),
        unobserved_balanced_accuracy_mean=("unobserved_balanced_accuracy", "mean"),
        ordinal_mae_mean=("ordinal_mae", "mean"),
        severe_miss_rate_mean=("severe_miss_rate", "mean"),
        quadratic_weighted_kappa_mean=("quadratic_weighted_kappa", "mean"),
        expected_mae_mean=("expected_mae", "mean"),
        expected_rmse_mean=("expected_rmse", "mean"),
        n_eval_unobserved=("n_eval_unobserved", "mean"),
        n_observed_excluded=("n_observed_excluded", "mean"),
        n_train=("n_train", "mean"),
    )
    return raw, summary.sort_values(
        "unobserved_accuracy_mean", ascending=False
    ).reset_index(drop=True)


def make_experiment(
    name,
    prior,
    acquisition_expectation,
    adaptive_unary_cfg=None,
    **overrides,
):
    experiment_cfg = {
        **overrides,
        "acquisition_expectation": acquisition_expectation,
    }
    return {
        "name": name,
        "prior": prior,
        "cfg": experiment_cfg,
        "adaptive_unary_cfg": adaptive_unary_cfg,
    }


def prepare_trial(experiment, base_cfg, problem_factory, run_id):
    cfg_run = replace(base_cfg, **experiment.get("cfg", {}))
    seed = cfg_run.seed + 5000 * run_id + experiment.get("seed_offset", 0)
    pretrain_mask = (
        make_trial_pretrain_mask(
            problem_factory.y_true, cfg_run, run_id, train_frac=0.20
        )
        if experiment["prior"] == "dnn20"
        else None
    )
    if "pretrain_masks" in experiment:
        pretrain_mask = np.asarray(experiment["pretrain_masks"][run_id], dtype=bool)
        if pretrain_mask.shape != problem_factory.y_true.shape:
            raise ValueError("Pretraining masks must match the complete field.")
    model_seed = trial_seed(cfg_run, run_id) if experiment["prior"] == "dnn20" else seed
    problem = problem_factory.make(
        experiment["prior"], model_seed, cfg_run, pretrain_mask=pretrain_mask
    )
    if "evaluation_masks" in experiment:
        evaluation = np.asarray(experiment["evaluation_masks"][run_id], dtype=bool)
        if evaluation.shape != problem_factory.y_true.shape or not evaluation.any():
            raise ValueError("Evaluation masks must identify a nonempty subset of the field.")
        if pretrain_mask is not None and np.any(evaluation & pretrain_mask):
            raise ValueError("Pretraining and evaluation masks must be disjoint.")
        local_eval = evaluation[problem["global_idx"]]
        problem["eval_mask"] = local_eval
        problem["eligible_mask"] = ~local_eval
        problem["acquisition_score_mask"] = np.ones(len(local_eval), dtype=bool)
    return cfg_run, seed, problem


def _config_metadata(experiment, cfg_run, run_id):
    return {
        "experiment": experiment["name"],
        "run_id": run_id,
        "prior": experiment["prior"],
        "beta": cfg_run.beta,
        "acquisition": cfg_run.acquisition,
        "acquisition_expectation": cfg_run.acquisition_expectation,
        "route_batch_size": cfg_run.route_batch_size,
        "abmal_candidate_batch_size": cfg_run.abmal_candidate_batch_size,
        "external_acquisition_pool_size": (
            cfg_run.external_acquisition_pool_size if cfg_run.acquisition == "abmal" else None
        ),
        "max_exact_route_batch": cfg_run.max_exact_route_batch,
        "unobserved_message_weight": cfg_run.unobserved_message_weight,
        "dnn_temperature": cfg_run.dnn_temperature,
        "lookahead_hops": cfg_run.lookahead_hops,
        "lookahead_iter": cfg_run.lookahead_iter,
        "local_hops": cfg_run.local_hops,
        "mf_max_iter": cfg_run.mf_max_iter,
        "mf_min_iter": cfg_run.mf_min_iter,
        "mf_eps": cfg_run.mf_eps,
        "n_agents": cfg_run.n_agents,
        "candidate_radius_m": cfg_run.candidate_radius_m,
        "grid_size_m": cfg_run.grid_size_m,
        "separation_radius_m": cfg_run.separation_radius_m,
        "graph_radius_m": cfg_run.radius_m,
        "total_observation_budget": cfg_run.total_observation_budget,
        "adaptive_unary": experiment["prior"] == "adaptive",
    }


def run_crf_config(
    experiment,
    base_cfg,
    problem_factory,
    n_runs=30,
    verbose=False,
    checkpoint_dir=None,
    resume=True,
):
    histories = []
    summaries = []
    cfg_trial = replace(base_cfg, **experiment.get("cfg", {}))
    checkpoints = TrialCheckpoints(
        checkpoint_dir, experiment["name"],
        dict(cfg=cfg_trial,
             experiment={k: v for k, v in experiment.items()
                         if k not in {"pretrain_masks", "evaluation_masks"}},
             coords=problem_factory.coords_m,
             features=problem_factory.features, acquisition_features=problem_factory.acquisition_features,
             labels=problem_factory.y_true, n_classes=problem_factory.n_classes),
        source_files=("experiments.py", "simulation.py", "inference.py", "routing.py",
                      "acquisition.py", "adaptive_unary.py", "utils.py", "metrics.py", "checkpoints.py"),
    )

    for run_id in range(n_runs):
        identity = dict(seed=cfg_trial.seed + 5000 * run_id + experiment.get("seed_offset", 0))
        for key in ("pretrain_masks", "evaluation_masks"):
            if key in experiment:
                identity[key] = experiment[key][run_id]
        cached = checkpoints.load(run_id, identity) if resume else None
        if cached is not None:
            cached_history, cached_summary = cached
            histories.append(cached_history)
            summaries.append(cached_summary)
            if verbose:
                print(f"{experiment['name']} | {run_id + 1}/{n_runs} cached | "
                      f"accuracy={cached_summary['final_acc']:.3f}", flush=True)
            continue
        cfg_run, seed, problem = prepare_trial(
            experiment, base_cfg, problem_factory, run_id
        )
        def report_progress(count, budget, elapsed):
            print(f"{experiment['name']} | trial {run_id + 1}/{n_runs} | "
                  f"{count}/{budget} observations | {elapsed:.0f}s", flush=True)

        result = run_sampling_simulation(
            base_phi=problem["base_phi"],
            pairwise_psi=problem["pairwise_psi"],
            y_true=problem["y_true"],
            graph=problem["graph"],
            edge_w=problem["edge_w"],
            coords_m=problem["coords_m"],
            acquisition_features=problem["acquisition_features"],
            cfg=cfg_run,
            run_name=f"{experiment['name']}_run{run_id}",
            eligible_mask=problem["eligible_mask"],
            eval_mask=problem["eval_mask"],
            seed=seed,
            adaptive_unary_cfg=experiment.get("adaptive_unary_cfg"),
            acquisition_score_mask=problem.get("acquisition_score_mask"),
            progress_callback=report_progress if verbose else None,
        )
        _, _, history, sample_log, _, _, _ = result
        online_elapsed_seconds = history.attrs["online_elapsed_seconds"]
        metadata = _config_metadata(experiment, cfg_run, run_id)
        history = history.assign(**metadata)
        histories.append(history)

        summary = summarize_history(history, experiment["name"]).iloc[0].to_dict()
        summary.update(problem["prior_info"])
        summary.update(metadata)
        summary["n_total_buildings"] = len(problem_factory.y_true)
        summary["n_total_labels"] = int(problem["prior_info"]["n_prior_train"]) + int(summary["obs"])
        summary["evaluation_protocol"] = "fixed_test" if "evaluation_masks" in experiment else "unobserved_field"
        summary["evaluation_id"] = (fingerprint(experiment["evaluation_masks"][run_id])
                                    if "evaluation_masks" in experiment else None)
        summary["initial_training_id"] = (fingerprint(experiment["pretrain_masks"][run_id])
                                          if "pretrain_masks" in experiment else None)
        summary["online_compute_seconds"] = online_elapsed_seconds
        summary["milliseconds_per_observation"] = (
            1000.0 * online_elapsed_seconds / max(summary["obs"], 1)
        )
        for column in (
            "mf_iterations",
            "mean_l1_belief_change_unobserved",
            "mean_l1_belief_change_local",
        ):
            summary[f"mean_{column}" if column == "mf_iterations" else column] = (
                float(sample_log[column].mean()) if len(sample_log) else np.nan
            )
        summary["adaptive_prior_updates"] = (
            int(sample_log["prior_updated"].sum())
            if "prior_updated" in sample_log
            else 0
        )
        checkpoints.save(run_id, identity, history, summary)
        summaries.append(summary)

        if verbose:
            print(
                f"{experiment['name']} | {run_id + 1}/{n_runs} "
                f"{'saved' if checkpoint_dir is not None else 'done'} | "
                f"accuracy={summary['final_acc']:.3f}", flush=True,
            )

    return pd.concat(histories, ignore_index=True), pd.DataFrame(summaries)


SUMMARY_ID_COLUMNS = [
    "external_acquisition_pool_size",
    "prior",
    "beta",
    "acquisition",
    "acquisition_expectation",
    "lookahead_hops",
    "lookahead_iter",
    "local_hops",
    "mf_max_iter",
    "mf_min_iter",
    "mf_eps",
    "unobserved_message_weight",
    "dnn_temperature",
    "route_batch_size",
    "abmal_candidate_batch_size",
    "max_exact_route_batch",
    "n_agents",
    "candidate_radius_m",
    "grid_size_m",
    "separation_radius_m",
    "graph_radius_m",
    "total_observation_budget",
    "adaptive_unary",
]


def aggregate_crf_summaries(raw_summary):
    id_columns = [c for c in SUMMARY_ID_COLUMNS if c in raw_summary.columns]
    summary = raw_summary.groupby(
        id_columns, dropna=False, as_index=False
    ).agg(
        n_runs=("run_id", "nunique"),
        n_trials=("run_id", "count"),
        source_experiments=(
            "experiment",
            lambda values: ",".join(sorted(set(map(str, values)))),
        ),
        n_removed_pretrain_nodes_mean=("n_removed_pretrain_nodes", "mean"),
        n_crf_nodes_mean=("n_crf_nodes", "mean"),
        graph_edges_mean=("graph_edges", "mean"),
        final_acc_mean=("final_acc", "mean"),
        final_acc_std=("final_acc", "std"),
        final_bal_acc_mean=("final_bal_acc", "mean"),
        final_ordinal_mae_mean=("final_ordinal_mae", "mean"),
        final_severe_miss_rate_mean=("final_severe_miss_rate", "mean"),
        final_quadratic_weighted_kappa_mean=(
            "final_quadratic_weighted_kappa", "mean"
        ),
        final_expected_mae_mean=("final_expected_mae", "mean"),
        final_expected_rmse_mean=("final_expected_rmse", "mean"),
        final_eval_unobserved_mean=("n_eval_unobserved", "mean"),
        final_observed_excluded_mean=("n_observed_excluded", "mean"),
        distance_per_obs_m_mean=("distance_per_obs_m", "mean"),
        milliseconds_per_observation_mean=(
            "milliseconds_per_observation", "mean"
        ),
        milliseconds_per_observation_std=(
            "milliseconds_per_observation", "std"
        ),
        best_acc_mean=("best_acc", "mean"),
        mean_mf_iterations=("mean_mf_iterations", "mean"),
        mean_l1_belief_change_unobserved=(
            "mean_l1_belief_change_unobserved", "mean"
        ),
        mean_l1_belief_change_local=("mean_l1_belief_change_local", "mean"),
        adaptive_prior_updates_mean=("adaptive_prior_updates", "mean"),
    )
    summary["experiment"] = summary.apply(method_label, axis=1)
    return summary.sort_values("final_acc_mean", ascending=False).reset_index(drop=True)


def run_experiment_suite(
    experiments,
    base_cfg,
    problem_factory,
    n_runs=30,
    verbose=False,
    checkpoint_dir=None,
    resume=True,
):
    histories = []
    summaries = []
    for experiment in experiments:
        history, summary = run_crf_config(
            experiment,
            base_cfg,
            problem_factory,
            n_runs=n_runs,
            verbose=verbose,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
        )
        histories.append(history)
        summaries.append(summary)

    history = pd.concat(histories, ignore_index=True)
    raw_summary = pd.concat(summaries, ignore_index=True)
    return history, raw_summary, aggregate_crf_summaries(raw_summary)


def run_diagnostic_suite(experiments, base_cfg, problem_factory, n_runs, n_bins=10):
    def prepare(experiment, run_id):
        return prepare_trial(experiment, base_cfg, problem_factory, run_id)

    return collect_diagnostics(
        experiments,
        n_runs=n_runs,
        prepare_trial=prepare,
        n_bins=n_bins,
    )


def run_against_baseline(
    alternatives,
    baseline_history,
    baseline_raw,
    base_cfg,
    problem_factory,
    n_runs,
    checkpoint_dir=None,
    resume=True,
):
    alternative_history, alternative_raw, _ = run_experiment_suite(
        alternatives,
        base_cfg,
        problem_factory,
        n_runs=n_runs,
        checkpoint_dir=checkpoint_dir,
        resume=resume,
    )
    history = pd.concat([baseline_history, alternative_history], ignore_index=True)
    raw = pd.concat([baseline_raw, alternative_raw], ignore_index=True)
    return history, raw, aggregate_crf_summaries(raw)


def field_and_budget_tables(
    y_true,
    coords_m,
    class_names,
    cfg,
    n_runs,
    method_priors=("uniform", "dnn20"),
):
    graph = build_radius_graph(coords_m, cfg.radius_m)
    degrees = np.asarray([len(x) for x in graph["neighbors"]], dtype=int)
    components = connected_component_sizes(graph)
    counts = np.bincount(y_true, minlength=len(class_names))
    width_m, height_m = np.ptp(coords_m, axis=0)

    field = pd.DataFrame([{
        "Buildings": len(y_true),
        **{name: int(counts[k]) for k, name in enumerate(class_names)},
        "Bounding-box area (km²)": width_m * height_m / 1e6,
        "Graph radius (m)": cfg.radius_m,
        "Edges": len(graph["edge_i"]),
        "Mean degree": degrees.mean(),
        "Connected components": len(components),
    }])

    budget_rows = []
    for run_id in range(n_runs):
        dnn_mask = (
            make_trial_pretrain_mask(y_true, cfg, run_id)
            if "dnn20" in method_priors
            else np.zeros(len(y_true), dtype=bool)
        )
        prior_specs = {
            "uniform": ("Uniform MRF", np.zeros(len(y_true), dtype=bool)),
            "adaptive": (
                "Adaptive-unary CRF",
                np.zeros(len(y_true), dtype=bool),
            ),
            "dnn20": ("DNN20-CRF", dnn_mask),
        }
        for prior in method_priors:
            method, prior_mask = prior_specs[prior]
            field_nodes = int((~prior_mask).sum())
            observations = min(cfg.total_observation_budget, field_nodes)
            budget_rows.append({
                "Method": method,
                "run_id": run_id,
                "Prior labels": int(prior_mask.sum()),
                "Field nodes": field_nodes,
                "Sequential observations": observations,
                "Final held-out nodes": field_nodes - observations,
                "Total labels accessed": int(prior_mask.sum()) + observations,
            })

    budget_raw = pd.DataFrame(budget_rows)
    value_columns = [
        "Prior labels",
        "Field nodes",
        "Sequential observations",
        "Final held-out nodes",
        "Total labels accessed",
    ]
    if not (budget_raw.groupby("Method")[value_columns].nunique() == 1).all().all():
        raise ValueError("Label budgets vary across trials.")
    budget = budget_raw.groupby("Method", as_index=False)[value_columns].first()
    return field, budget_raw, budget


def completion_time_tables(history, cfg, speed_kmh=10.0):
    final_rows = (
        history.sort_values(["experiment", "run_id", "observed", "time"])
        .groupby(["experiment", "run_id"], as_index=False)
        .tail(1)
        .copy()
    )
    final_rows["Variant"] = final_rows["n_agents"].map({
        1: "One agent",
        3: "Three agents (baseline)",
    })
    speed_mps = speed_kmh / 3.6
    final_rows["completion_hours"] = (
        final_rows["time"] * cfg.agent_speed_m_per_step / speed_mps / 3600.0
    )
    raw = final_rows[[
        "Variant",
        "experiment",
        "run_id",
        "n_agents",
        "observed",
        "completion_hours",
    ]]
    summary = raw.groupby(["Variant", "n_agents"], as_index=False).agg(
        completion_hours_mean=("completion_hours", "mean"),
        completion_hours_std=("completion_hours", "std"),
    )
    return raw, summary


def compact_float_token(value):
    if pd.isna(value):
        return "na"
    if abs(float(value) - int(float(value))) < 1e-9:
        return str(int(float(value)))
    return f"{float(value):.3g}".replace(".", "p")


def make_parameter_grid(
    lambdas,
    radii_m,
    betas,
    baseline_key,
    prior="dnn20",
    acquisition_expectation="prior",
    adaptive_unary_cfg=None,
):
    """Create every non-baseline point in a λ × radius × β grid."""
    experiments = []
    for reliability_lambda, radius_m, beta in product(lambdas, radii_m, betas):
        key = (reliability_lambda, radius_m, beta)
        if key == baseline_key:
            continue
        token = "_".join(compact_float_token(value) for value in key)
        experiments.append(
            make_experiment(
                f"ablation_parameter_{token}",
                prior,
                acquisition_expectation=acquisition_expectation,
                adaptive_unary_cfg=adaptive_unary_cfg,
                unobserved_message_weight=reliability_lambda,
                radius_m=radius_m,
                beta=beta,
            )
        )
    return experiments
