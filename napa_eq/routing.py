from itertools import permutations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

from acquisition import local_candidate_score
from inference import entropy


def sample_acquisition_pool(available, pool_size, rng):
    """Uniformly sample eligible nodes; None preserves the complete pool."""
    nodes = np.flatnonzero(available)
    if pool_size is None:
        return nodes
    if isinstance(pool_size, (bool, np.bool_)) or not isinstance(pool_size, (int, np.integer)) or pool_size < 1:
        raise ValueError("external_acquisition_pool_size must be a positive integer or None.")
    if len(nodes) <= pool_size:
        return nodes
    return np.sort(rng.choice(nodes, size=pool_size, replace=False))


def grid_cell_ids(coords_m, grid_size_m, origin=None):
    """Return integer grid-cell coordinates for every point."""
    coords_m = np.asarray(coords_m, dtype=float)
    if origin is None:
        origin = coords_m.min(axis=0)
    return np.floor((coords_m - origin) / grid_size_m).astype(int)


def node_cell_keys(coords_m, grid_size_m):
    cells = grid_cell_ids(coords_m, grid_size_m)
    return np.array([f"{cx}_{cy}" for cx, cy in cells], dtype=object)


def reserved_nodes_for_other_agents(agents, agent_id, observed, eligible_mask):
    """All current targets and queued route nodes of other agents."""
    reserved = []
    for a in agents:
        if a["id"] == agent_id:
            continue
        if a.get("target") is not None and (not observed[a["target"]]) and eligible_mask[a["target"]]:
            reserved.append(a["target"])
        for node in a.get("route", []):
            if (not observed[node]) and eligible_mask[node]:
                reserved.append(node)
    return np.array(sorted(set(reserved)), dtype=int)


def choose_one_candidate_in_cell(nodes, beliefs):
    if len(nodes) == 0:
        return None
    values = entropy(beliefs[nodes])
    return int(nodes[np.argmax(values)])


def grid_candidate_nodes(
    coords_m,
    beliefs,
    observed,
    eligible_mask,
    agent_xy,
    reserved_nodes,
    cfg,
):
    """
    Candidate generation:
      1. keep unobserved eligible buildings within candidate radius;
      2. enforce separation from other agents' current/queued targets;
      3. within each grid cell, keep one representative building.

    Observed grid cells remain eligible if they contain unobserved buildings.
    """
    available = eligible_mask & (~observed)
    if not available.any():
        return np.array([], dtype=int)

    cell_keys = node_cell_keys(coords_m, cfg.grid_size_m)
    dist_to_agent = np.linalg.norm(coords_m - agent_xy[None, :], axis=1)
    feasible = available & (dist_to_agent <= cfg.candidate_radius_m)

    if len(reserved_nodes) > 0:
        feasible[np.asarray(reserved_nodes, dtype=int)] = False
        reserved_xy = coords_m[reserved_nodes]
        d_reserved, _ = cKDTree(reserved_xy).query(coords_m, k=1)
        feasible &= d_reserved >= cfg.separation_radius_m

    feasible_idx = np.where(feasible)[0]
    if len(feasible_idx) == 0:
        return np.array([], dtype=int)

    cell_to_nodes = {}
    for node in feasible_idx:
        cell_to_nodes.setdefault(cell_keys[node], []).append(int(node))

    selected = []
    for nodes in cell_to_nodes.values():
        chosen = choose_one_candidate_in_cell(np.array(nodes, dtype=int), beliefs)
        if chosen is not None:
            selected.append(chosen)

    return np.array(sorted(set(selected)), dtype=int)


def nearest_available_node(coords_m, observed, eligible_mask, agent_xy, reserved_nodes=None):
    available = eligible_mask & (~observed)
    if reserved_nodes is not None:
        available[np.asarray(reserved_nodes, dtype=int)] = False
    available_idx = np.flatnonzero(available)
    if len(available_idx) == 0:
        return None
    d = np.linalg.norm(coords_m[available_idx] - agent_xy[None, :], axis=1)
    return int(available_idx[np.argmin(d)])


def greedy_route_order(start_xy, target_nodes, coords_m):
    """Nearest-neighbor route ordering. Used as a safe fallback for larger batches."""
    remaining = list(map(int, target_nodes))
    route = []
    current = np.asarray(start_xy, dtype=float)
    while remaining:
        d = np.linalg.norm(coords_m[remaining] - current[None, :], axis=1)
        j = int(np.argmin(d))
        node = remaining.pop(j)
        route.append(node)
        current = coords_m[node]
    return route


def solve_open_tsp(start_xy, target_nodes, coords_m, max_exact_route_batch=7):
    """
    Open-route TSP from current agent position through selected target nodes.

    Exact enumeration is factorial in route_batch_size. It is fine for 3--5
    targets, marginal at 7, and completely unreasonable at 10. This function
    therefore uses exact search only up to max_exact_route_batch and falls back
    to greedy nearest-neighbor above that.
    """
    target_nodes = list(map(int, target_nodes))
    if len(target_nodes) <= 1:
        return target_nodes

    if len(target_nodes) > int(max_exact_route_batch):
        return greedy_route_order(start_xy, target_nodes, coords_m)

    best_route = None
    best_dist = np.inf
    for perm in permutations(target_nodes):
        total = np.linalg.norm(coords_m[perm[0]] - start_xy)
        for u, v in zip(perm[:-1], perm[1:]):
            total += np.linalg.norm(coords_m[v] - coords_m[u])
        if total < best_dist:
            best_dist = total
            best_route = list(perm)
    return best_route


def weighted_batch_medoids(
    candidate_nodes,
    acquisition_features,
    weights,
    n_clusters,
    random_state,
):
    """Return distinct data points nearest MI-weighted cluster centroids."""
    candidate_nodes = np.asarray(candidate_nodes, dtype=int)
    n_clusters = min(int(n_clusters), len(candidate_nodes))
    if n_clusters < 1:
        return np.empty(0, dtype=int)
    weights = np.asarray(weights, dtype=float)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = weights - weights.min() + 1e-12
    weights /= weights.mean()
    candidate_features = acquisition_features[candidate_nodes]
    clustering = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=int(random_state),
    ).fit(candidate_features, sample_weight=weights)
    squared_distances = np.sum(
        np.square(
            clustering.cluster_centers_[:, None, :]
            - candidate_features[None, :, :]
        ),
        axis=2,
    )

    selected = []
    used = set()
    for distances in squared_distances:
        for local_index in np.argsort(distances):
            node = int(candidate_nodes[local_index])
            if node not in used:
                selected.append(node)
                used.add(node)
                break
    return np.asarray(selected, dtype=int)


def plan_agent_route(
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
    cfg,
    rng,
    acquisition_features=None,
):
    agent = agents[agent_id]
    agent_xy = agent["pos"]
    if acquisition_features is None:
        acquisition_features = coords_m
    acquisition_features = np.asarray(acquisition_features, dtype=float)
    if acquisition_features.ndim != 2 or len(acquisition_features) != len(coords_m):
        raise ValueError(
            "acquisition_features must have one feature row per building."
        )

    reserved = reserved_nodes_for_other_agents(agents, agent_id, observed, eligible_mask)

    if cfg.acquisition == "abmal":
        available = eligible_mask & (~observed)
        if len(reserved):
            available[reserved] = False
        candidates = sample_acquisition_pool(
            available, getattr(cfg, "external_acquisition_pool_size", None), rng
        )
    else:
        candidates = grid_candidate_nodes(
            coords_m=coords_m,
            beliefs=beliefs,
            observed=observed,
            eligible_mask=eligible_mask,
            agent_xy=agent_xy,
            reserved_nodes=reserved,
            cfg=cfg,
        )

    if len(candidates) == 0:
        fallback = nearest_available_node(coords_m, observed, eligible_mask, agent_xy, reserved)
        if fallback is None:
            return [], pd.DataFrame()
        cell_key = node_cell_keys(coords_m, cfg.grid_size_m)[fallback]
        return [fallback], pd.DataFrame([{"node": fallback, "score": np.nan, "fallback": True, "cell": cell_key, "candidate_generation": "fallback_nearest"}])

    rows = []
    cell_keys = node_cell_keys(coords_m, cfg.grid_size_m)
    for node in candidates:
        score, info = local_candidate_score(
            candidate=node,
            beliefs=beliefs,
            base_phi=base_phi,
            pairwise_psi=pairwise_psi,
            y_true=y_true,
            observed=observed,
            eval_mask=eval_mask,
            graph=graph,
            cfg=cfg,
            rng=rng,
        )
        rows.append({"node": int(node), "score": score, "fallback": False, "cell": cell_keys[node], "candidate_generation": "candidate_pool", **info})

    cand_df = pd.DataFrame(rows).sort_values("score", ascending=False)
    if cfg.acquisition == "abmal":
        medoids = weighted_batch_medoids(
            candidates,
            acquisition_features,
            cand_df.set_index("node").loc[candidates, "score"].to_numpy(),
            cfg.abmal_candidate_batch_size,
            random_state=cfg.seed + int(observed.sum()),
        )
        selected = medoids
        cand_df = cand_df[cand_df["node"].isin(medoids)].copy()
        cand_df["selected_for_route"] = cand_df["node"].isin(selected)
        cand_df["candidate_generation"] = "abmal_weighted_clusters"
    else:
        selected = cand_df.head(cfg.route_batch_size)["node"].to_numpy(dtype=int)
    route = solve_open_tsp(
        agent_xy,
        selected,
        coords_m,
        max_exact_route_batch=cfg.max_exact_route_batch,
    )
    return route, cand_df
