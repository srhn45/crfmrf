"""Short acquisition timing loops over the complete Napa field."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pandas as pd

from checkpoints import TrialCheckpoints
from gaussian_process import (
    OrdinalGaussianProcess,
    RationalQuadraticKernel,
    build_radius_neighbor_graph,
    ordinal_gaussian_probabilities,
    plan_gp_agent_route,
)
from inference import one_hot


def acquisition_timing_table(raw):
    """Amortize planning over selected buildings, accounting for batch size."""
    summary = raw.groupby(["regime", "acquisition"], sort=False).agg(
        decisions=("acquisition_seconds", "size"),
        seconds=("acquisition_seconds", "sum"),
        selected=("n_selected", "sum"),
    ).reset_index()
    summary["ms / decision"] = 1000 * summary["seconds"] / summary["decisions"]
    summary["ms / selected building"] = 1000 * summary["seconds"] / summary["selected"]
    summary["acquisition"] = summary["acquisition"].map({
        "entropy": "Entropy reduction", "mi_alk": "MI-ALK", "abmal": "A-BMAL",
    })
    return summary.rename(columns={
        "regime": "Pretraining", "acquisition": "Acquisition", "decisions": "Decisions",
    })[["Pretraining", "Acquisition", "Decisions", "ms / decision", "ms / selected building"]]


def run_acquisition_timing_benchmark(
    coords_m, y_true, kernel_inputs, cfg, initial_training_masks, *,
    n_rounds=3, warm_start_size=30, kernel=None, noise_variance=0.25,
    mi_epsilon=0.90, mi_max_neighbors=250, hyperparameter_maxiter=25,
    output_path=None, verbose=True,
    checkpoint_dir=None, resume=True, detailed_progress=False,
    include_pretraining=True,
):
    """Time three real, full-pool acquisition rounds per policy and regime.

    All policies share the fitted initial GP and warm-up labels in each trial.
    Thereafter each observes its complete selected batch and refits before
    replanning. Timing covers candidate generation, scoring, selection and
    route ordering. GP setup/updates are separate. No accuracy claim is made.
    """
    if n_rounds < 1 or warm_start_size < 1:
        raise ValueError("n_rounds and warm_start_size must be positive.")
    coords_m = np.asarray(coords_m, dtype=float)
    kernel_inputs = np.asarray(kernel_inputs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    if len(coords_m) != len(y_true) or len(kernel_inputs) != len(y_true):
        raise ValueError("Coordinates, features, and labels must have matching rows.")
    cfg = replace(cfg, n_agents=1, external_acquisition_pool_size=None)
    if kernel is None:
        kernel = RationalQuadraticKernel(length_scale=np.ones(kernel_inputs.shape[1]))
    checkpoints = TrialCheckpoints(
        checkpoint_dir, "full_pool_acquisition_timing",
        dict(coords=coords_m, labels=y_true, features=kernel_inputs, cfg=cfg, kernel=kernel,
             n_rounds=n_rounds, warm_start_size=warm_start_size, noise_variance=noise_variance,
             mi_epsilon=mi_epsilon, mi_max_neighbors=mi_max_neighbors,
             hyperparameter_maxiter=hyperparameter_maxiter,
             include_pretraining=bool(include_pretraining)),
        source_files=("acquisition_benchmarks.py", "gaussian_process.py", "routing.py",
                      "inference.py", "metrics.py", "checkpoints.py"),
    )
    n_classes = int(y_true.max()) + 1
    records = []
    output_path = Path(output_path) if output_path is not None else None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        if output_path is not None:
            pd.DataFrame(records).to_csv(output_path, index=False)

    for run_id, initial_mask in enumerate(initial_training_masks):
        initial_mask = np.asarray(initial_mask, dtype=bool)
        if initial_mask.shape != y_true.shape:
            raise ValueError("Each training mask must match the complete field.")
        identity = dict(seed=cfg.seed + 5000 * run_id, initial_mask=initial_mask)
        cached = checkpoints.load(run_id, identity) if resume else None
        if cached is not None:
            records.extend(cached[0].to_dict("records"))
            checkpoint()
            if verbose:
                print(f"Acquisition timing | trial {run_id + 1} cached", flush=True)
            continue
        trial_start = len(records)
        regimes = [("None", np.zeros(len(y_true), bool))]
        if include_pretraining:
            regimes.insert(0, ("20% labels", initial_mask))
        for regime, mask in regimes:
            active = ~mask
            coords, X, labels = coords_m[active], kernel_inputs[active], y_true[active]
            if len(labels) < 2:
                raise ValueError("Timing requires at least two active buildings.")
            seed = cfg.seed + 5000 * run_id
            warm = np.random.default_rng(seed).choice(
                len(labels), min(warm_start_size, len(labels) - 1), replace=False
            )
            graph = build_radius_neighbor_graph(coords, cfg.radius_m)
            initial_observed = np.zeros(len(labels), dtype=bool)
            initial_observed[warm] = True
            if detailed_progress:
                print(f"Timing | {regime} | trial {run_id + 1} | fitting shared initial GP", flush=True)
            start = time.perf_counter()
            base_gp = OrdinalGaussianProcess(kernel, n_classes, noise_variance)
            base_gp.fit(
                np.concatenate([kernel_inputs[mask], X[warm]]),
                np.concatenate([y_true[mask], labels[warm]]),
            )
            base_gp.optimize_hyperparameters(maxiter=hyperparameter_maxiter)
            initial_posterior = base_gp.posterior(X, return_projection=True)
            initial_fit_seconds = time.perf_counter() - start

            for policy in ("entropy", "mi_alk", "abmal"):
                gp = deepcopy(base_gp)
                observed = initial_observed.copy()
                mean, variance, projection = initial_posterior
                beliefs = ordinal_gaussian_probabilities(mean, variance, n_classes)
                beliefs[observed] = one_hot(labels[observed], n_classes)
                acquisition_prior = beliefs.copy()
                eligible = np.ones(len(labels), dtype=bool)
                agents = [{"id": 0, "pos": coords[warm[-1]].copy(), "route": [], "target": None}]
                rng = np.random.default_rng(seed)

                for round_id in range(n_rounds):
                    remaining = int((~observed).sum())
                    if not remaining:
                        break
                    if detailed_progress:
                        print(f"Timing | {regime} | {policy} | round {round_id + 1}/{n_rounds} | "
                              f"{remaining} unobserved buildings", flush=True)
                    start = time.perf_counter()
                    route, diagnostics = plan_gp_agent_route(
                        0, agents, beliefs, mean, variance, projection, gp,
                        observed, eligible, eligible, graph, coords, X, cfg,
                        acquisition_policy=policy, mi_epsilon=mi_epsilon,
                        mi_max_neighbors=mi_max_neighbors,
                        abmal_candidate_batch_size=cfg.abmal_candidate_batch_size, rng=rng,
                        acquisition_prior=acquisition_prior,
                    )
                    seconds = time.perf_counter() - start
                    if not route or len(set(route)) != len(route) or observed[route].any():
                        raise RuntimeError("Acquisition returned an empty or invalid batch.")
                    record = {
                        "run_id": run_id, "regime": regime, "acquisition": policy,
                        "round": round_id + 1, "n_field": len(labels),
                        "n_pretraining_labels": int(mask.sum()), "n_warmup_labels": len(warm),
                        "n_gp_labels": gp.n_observations, "n_unobserved": remaining,
                        "n_candidates": int(diagnostics["n_candidates"].iloc[0])
                            if "n_candidates" in diagnostics else len(route),
                        "n_selected": len(route), "selected_nodes": repr(list(map(int, route))),
                        "external_acquisition_pool_size": None,
                        "mi_epsilon": mi_epsilon, "mi_max_neighbors": mi_max_neighbors,
                        "acquisition_seconds": seconds,
                        "shared_initial_fit_seconds": initial_fit_seconds,
                        "gp_update_seconds": np.nan,
                    }
                    records.append(record)
                    checkpoint()
                    if detailed_progress:
                        print(f"  {seconds:.3f} s / decision; "
                              f"{1000 * seconds / len(route):.1f} ms / selected building", flush=True)
                    # Only updates needed for the next timed decision are executed.
                    if round_id + 1 < n_rounds and len(route) < remaining:
                        start = time.perf_counter()
                        for node in route:
                            gp.add_observation(X[node], labels[node])
                            observed[node] = True
                        agents[0]["pos"] = coords[route[-1]].copy()
                        gp.optimize_hyperparameters(maxiter=hyperparameter_maxiter)
                        mean, variance, projection = gp.posterior(X, return_projection=True)
                        beliefs = ordinal_gaussian_probabilities(mean, variance, n_classes)
                        beliefs[observed] = one_hot(labels[observed], n_classes)
                        record["gp_update_seconds"] = time.perf_counter() - start
                        checkpoint()
                    else:
                        break

        checkpoints.save(run_id, identity, pd.DataFrame(records[trial_start:]), {"run_id": run_id})
        if verbose:
            print(f"Acquisition timing | trial {run_id + 1} "
                  f"{'saved' if checkpoint_dir is not None else 'done'}", flush=True)

    if not records:
        raise ValueError("Provide at least one trial's initial training mask.")
    raw = pd.DataFrame(records)
    return raw, acquisition_timing_table(raw)
