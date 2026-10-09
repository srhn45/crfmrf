import time

import numpy as np
import pandas as pd

from inference import entropy, graph_hop_nodes, mean_field_inference, softmax_neg_energy
from metrics import compute_metrics, posterior_calibration_metrics
from routing import node_cell_keys, plan_agent_route


def choose_spread_initial_nodes(coords_m, eligible_mask, n_agents, seed=0):
    rng = np.random.default_rng(seed)
    available = np.where(eligible_mask)[0]
    if int(n_agents) < 1:
        raise ValueError("n_agents must be at least one.")
    if len(available) < int(n_agents):
        raise ValueError("The eligible field has fewer nodes than agents.")
    first = int(rng.choice(available))
    selected = [first]

    while len(selected) < n_agents:
        d_to_selected = np.min(
            np.linalg.norm(coords_m[available, None, :] - coords_m[selected][None, :, :], axis=2),
            axis=1,
        )
        for s in selected:
            d_to_selected[available == s] = -np.inf
        selected.append(int(available[np.argmax(d_to_selected)]))

    return selected


def total_agent_distance(agents):
    return float(sum(a["distance_m"] for a in agents))


def advance_agents(agents, coords_m, elapsed):
    """Accumulate every agent's travel, including unfinished legs."""
    for agent in agents:
        remaining = float(agent["remaining_time"])
        if not np.isfinite(remaining):
            continue
        target = agent["target"]
        if target is not None:
            fraction = min(float(elapsed) / remaining, 1.0) if remaining > 0 else 1.0
            displacement = (coords_m[target] - agent["pos"]) * fraction
            agent["distance_m"] += float(np.linalg.norm(displacement))
            agent["pos"] = agent["pos"] + displacement
        agent["remaining_time"] = max(0.0, remaining - elapsed)


def assign_next_leg(
    agent_id,
    agents,
    beliefs,
    base_phi,
    pairwise_psi,
    y_true,
    observed,
    eval_mask,
    eligible_mask,
    graph,
    coords_m,
    acquisition_features,
    cfg,
    rng,
    current_time,
    leg_records,
    candidate_records,
):
    agent = agents[agent_id]
    if observed.sum() >= cfg.total_observation_budget:
        agent["target"] = None
        agent["remaining_time"] = np.inf
        return

    while True:
        agent["route"] = [node for node in agent["route"] if eligible_mask[node] and (not observed[node])]

        if len(agent["route"]) == 0:
            route, cand_df = plan_agent_route(
                agent_id=agent_id,
                agents=agents,
                beliefs=beliefs,
                base_phi=base_phi,
                pairwise_psi=pairwise_psi,
                y_true=y_true,
                observed=observed,
                eval_mask=eval_mask,
                eligible_mask=eligible_mask,
                graph=graph,
                coords_m=coords_m,
                cfg=cfg,
                rng=rng,
                acquisition_features=acquisition_features,
            )
            agent["route"] = route
            if cand_df is not None and len(cand_df) > 0:
                tmp = cand_df.copy()
                tmp["agent"] = agent_id
                tmp["time"] = current_time
                candidate_records.append(tmp)

        if len(agent["route"]) == 0:
            agent["target"] = None
            agent["remaining_time"] = np.inf
            return

        target = int(agent["route"].pop(0))
        if observed[target] or (not eligible_mask[target]):
            continue

        start = agent["pos"].copy()
        end = coords_m[target].copy()
        dist = float(np.linalg.norm(end - start))
        travel_time = dist / max(cfg.agent_speed_m_per_step, 1e-12)

        agent["target"] = target
        agent["remaining_time"] = travel_time
        agent["leg_start_pos"] = start
        agent["leg_end_pos"] = end
        agent["leg_start_time"] = current_time
        agent["leg_end_time"] = current_time + travel_time

        leg_records.append({
            "agent": agent_id,
            "from_x": start[0], "from_y": start[1],
            "to_x": end[0], "to_y": end[1],
            "target": target,
            "start_time": current_time,
            "end_time": current_time + travel_time,
            "distance_m": dist,
        })
        return


def run_sampling_simulation(
    base_phi,
    pairwise_psi,
    y_true,
    graph,
    edge_w,
    coords_m,
    cfg,
    run_name,
    eligible_mask=None,
    eval_mask=None,
    seed=None,
    adaptive_unary_cfg=None,
    acquisition_features=None,
    acquisition_score_mask=None,
    progress_callback=None,
):
    if adaptive_unary_cfg is not None:
        from adaptive_unary import fit_adaptive_unary, should_update_adaptive_unary

    if seed is None:
        seed = cfg.seed
    rng = np.random.default_rng(seed)

    base_phi = np.asarray(base_phi, dtype=float).copy()
    if acquisition_features is None:
        acquisition_features = coords_m
    acquisition_features = np.asarray(acquisition_features, dtype=float)
    n, K = base_phi.shape
    if acquisition_features.ndim != 2 or len(acquisition_features) != n:
        raise ValueError(
            "acquisition_features must be a two-dimensional array with one row per node."
        )
    if eligible_mask is None:
        eligible_mask = np.ones(n, dtype=bool)
    if eval_mask is None:
        eval_mask = eligible_mask.copy()

    score_mask = eval_mask if acquisition_score_mask is None else np.asarray(acquisition_score_mask, dtype=bool)
    if score_mask.shape != (n,):
        raise ValueError("acquisition_score_mask must match the active field.")
    observed = np.zeros(n, dtype=bool)
    beliefs = softmax_neg_energy(base_phi)

    init_nodes = choose_spread_initial_nodes(coords_m, eligible_mask, cfg.n_agents, seed=seed)
    agents = []
    for a, node in enumerate(init_nodes):
        agents.append({
            "id": a,
            "pos": coords_m[node].copy(),
            "route": [],
            "target": None,
            "remaining_time": 0.0,
            "distance_m": 0.0,
        })

    agent_initial = pd.DataFrame([
        {"agent": a["id"], "x": a["pos"][0], "y": a["pos"][1]} for a in agents
    ])

    current_time = 0.0
    prior_model_fitted = False
    prior_update_count = 0
    prior_models = ""
    history = [compute_metrics(beliefs, y_true, observed, eval_mask, coords_m, cfg, total_agent_distance(agents), current_time)]
    sample_records = []
    leg_records = []
    candidate_records = []
    online_start = time.perf_counter()
    if progress_callback is not None:
        progress_callback(0, cfg.total_observation_budget, 0.0)
    for a in range(cfg.n_agents):
        assign_next_leg(
            a, agents, beliefs, base_phi, pairwise_psi, y_true, observed,
            score_mask, eligible_mask, graph, coords_m, acquisition_features,
            cfg, rng,
            current_time, leg_records, candidate_records,
        )

    while observed.sum() < cfg.total_observation_budget and (eligible_mask & ~observed).any():
        remaining = np.array([a["remaining_time"] for a in agents], dtype=float)
        if not np.isfinite(remaining).any():
            break

        arriving_agent = int(np.nanargmin(remaining))
        dt = float(remaining[arriving_agent])
        current_time += dt

        advance_agents(agents, coords_m, dt)

        agent = agents[arriving_agent]
        target = agent["target"]

        if target is None:
            assign_next_leg(
                arriving_agent, agents, beliefs, base_phi, pairwise_psi, y_true,
                observed, score_mask, eligible_mask, graph, coords_m,
                acquisition_features, cfg, rng,
                current_time, leg_records, candidate_records,
            )
            continue

        travel_dist = float(np.linalg.norm(coords_m[target] - agent["pos"]))
        agent["distance_m"] += travel_dist
        agent["pos"] = coords_m[target].copy()

        if (not observed[target]) and eligible_mask[target]:
            before = beliefs.copy()
            observed[target] = True
            prior_updated = False
            if (
                adaptive_unary_cfg is not None
                and should_update_adaptive_unary(observed.sum(), adaptive_unary_cfg)
            ):
                updated_phi, prior_info = fit_adaptive_unary(
                    coords_m,
                    observed,
                    y_true,
                    n_classes=K,
                    cfg=adaptive_unary_cfg,
                    seed=int(seed) + int(observed.sum()),
                )
                if prior_info["fitted"]:
                    base_phi = updated_phi
                    prior_model_fitted = True
                    prior_updated = True
                    prior_update_count += 1
                    prior_models = prior_info["models"]

            beliefs, mf_info = mean_field_inference(base_phi, pairwise_psi, y_true, observed, graph, edge_w, cfg, init_beliefs=beliefs, focus_node=target)
            mean_l1_change = float(np.abs(beliefs[~observed] - before[~observed]).sum(axis=1).mean()) if (~observed).any() else np.nan
            local_nodes = graph_hop_nodes(graph["neighbors"], int(target), cfg.local_hops)
            local_unobserved = local_nodes[~observed[local_nodes]]
            local_l1_change = float(np.abs(beliefs[local_unobserved] - before[local_unobserved]).sum(axis=1).mean()) if len(local_unobserved) else np.nan

            sample_records.append({
                "run": run_name,
                "time": current_time,
                "agent": arriving_agent,
                "node": int(target),
                "cell": node_cell_keys(coords_m, cfg.grid_size_m)[target],
                "true_label": int(y_true[target]),
                "x": coords_m[target, 0],
                "y": coords_m[target, 1],
                "total_distance_m": total_agent_distance(agents),
                "mf_iterations": mf_info["iterations"],
                "mf_delta": mf_info["delta"],
                "mf_delta_nodes": mf_info.get("delta_nodes", np.nan),
                "mean_l1_belief_change_unobserved": mean_l1_change,
                "mean_l1_belief_change_local": local_l1_change,
                "adaptive_unary": adaptive_unary_cfg is not None,
                "prior_model_fitted": prior_model_fitted,
                "prior_updated": prior_updated,
                "prior_update_count": prior_update_count,
                "prior_models": prior_models,
            })

            history.append(compute_metrics(beliefs, y_true, observed, eval_mask, coords_m, cfg, total_agent_distance(agents), current_time))
            count = int(observed.sum())
            if progress_callback is not None and (count % 50 == 0 or count == cfg.total_observation_budget):
                progress_callback(count, cfg.total_observation_budget, time.perf_counter() - online_start)

        agent["target"] = None
        agent["remaining_time"] = 0.0
        assign_next_leg(
            arriving_agent, agents, beliefs, base_phi, pairwise_psi, y_true,
            observed, score_mask, eligible_mask, graph, coords_m,
            acquisition_features, cfg, rng,
            current_time, leg_records, candidate_records,
        )

    if history:
        history[-1]["total_distance_m"] = total_agent_distance(agents)
        history[-1]["distance_per_observation_m"] = (
            total_agent_distance(agents) / max(int(observed.sum()), 1)
        )

    online_elapsed_seconds = time.perf_counter() - online_start
    history = pd.DataFrame(history)
    history.attrs["online_elapsed_seconds"] = online_elapsed_seconds
    sample_log = pd.DataFrame(sample_records)
    leg_log = pd.DataFrame(leg_records)
    candidate_diag = pd.concat(candidate_records, ignore_index=True) if candidate_records else pd.DataFrame()

    return beliefs, observed, history, sample_log, leg_log, candidate_diag, agent_initial


def collect_diagnostics(experiments, n_runs, prepare_trial, n_bins=10):
    """Collect online runtime and held-out posterior diagnostics.

    ``prepare_trial(exp, run_id)`` must return ``(cfg_run, seed, problem)``.
    Problem construction occurs before timing.
    """
    runtime_rows = []
    calibration_rows = []
    prediction_frames = []

    for exp in experiments:
        for run_id in range(n_runs):
            cfg_run, run_seed, problem = prepare_trial(exp, run_id)
            prior_kind = exp["prior"]
            model = {
                "uniform": "MRF",
                "dnn20": "DNN-CRF",
                "adaptive": "Adaptive-unary CRF",
            }[prior_kind]
            policy = {"entropy_change": "entropy reduction", "random": "random", "abmal": "A-BMAL"}[cfg_run.acquisition]
            agent_text = "1 agent" if cfg_run.n_agents == 1 else f"{cfg_run.n_agents} agents"
            method = f"{model}, {policy} ({agent_text})"

            start = time.perf_counter()
            result = run_sampling_simulation(
                base_phi=problem["base_phi"],
                pairwise_psi=problem["pairwise_psi"],
                y_true=problem["y_true"],
                graph=problem["graph"],
                edge_w=problem["edge_w"],
                coords_m=problem["coords_m"],
                acquisition_features=problem["acquisition_features"],
                cfg=cfg_run,
                run_name=f"{exp['name']}_diagnostic_run{run_id}",
                eligible_mask=problem["eligible_mask"],
                eval_mask=problem["eval_mask"],
                seed=run_seed,
                adaptive_unary_cfg=exp.get("adaptive_unary_cfg"),
                acquisition_score_mask=problem.get("acquisition_score_mask"),
            )
            wall_s = time.perf_counter() - start

            beliefs, observed, _, _, _, _, _ = result
            n_observed = int(observed.sum())
            score_mask = problem["eval_mask"] & (~observed)
            probs = np.clip(beliefs[score_mask], 1e-12, 1.0)
            labels = problem["y_true"][score_mask]
            pred = probs.argmax(axis=1)

            runtime_rows.append({
                "Method": method,
                "run_id": run_id,
                "nodes": int(len(problem["y_true"])),
                "observations": n_observed,
                "milliseconds_per_observation": 1000.0 * wall_s / max(n_observed, 1),
                "observations_per_second": n_observed / max(wall_s, 1e-12),
            })
            calibration_rows.append({
                "Method": method,
                "run_id": run_id,
                **posterior_calibration_metrics(probs, labels, n_bins=n_bins),
            })
            prediction_frames.append(pd.DataFrame({
                "Method": method,
                "run_id": run_id,
                "global_node": problem["global_idx"][score_mask],
                "confidence": probs.max(axis=1),
                "entropy": entropy(probs),
                "correct": (pred == labels).astype(int),
                "absolute_ordinal_error": np.abs(pred - labels),
            }))

            print(
                f"{method:34s} | run {run_id + 1}/{n_runs} | "
                f"{1000.0 * wall_s / max(n_observed, 1):.1f} ms/observation"
            )

    return (
        pd.DataFrame(runtime_rows),
        pd.DataFrame(calibration_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )
