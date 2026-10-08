import numpy as np

from inference import (
    entropy,
    graph_hop_nodes,
    node_reliability,
    one_hot,
    softmax_neg_energy,
)


def local_update_and_boundary_nodes(graph, update_nodes):
    """
    Return the local update set S and frozen boundary set B.

    S contains the h-hop candidate neighborhood. B contains outside nodes that
    neighbor S. Boundary nodes are not updated; their current beliefs provide
    fixed external messages into S.
    """
    update_nodes = np.array(sorted(set(map(int, update_nodes))), dtype=int)
    update_set = set(update_nodes.tolist())

    boundary = set()
    for u in update_nodes:
        for v in graph["neighbors"][int(u)]:
            if int(v) not in update_set:
                boundary.add(int(v))

    boundary_nodes = np.array(sorted(boundary), dtype=int)
    return update_nodes, boundary_nodes


def build_local_directed_message_edges(graph, update_nodes, boundary_nodes):
    """
    Build directed source -> target message edges for local lookahead.

    Targets are only nodes in update_nodes. Sources may be update nodes or
    frozen boundary nodes. This means h+1-hop nodes can influence the h-hop
    local region as boundary conditions, but they are not themselves updated.
    """
    update_nodes = np.asarray(update_nodes, dtype=int)
    boundary_nodes = np.asarray(boundary_nodes, dtype=int)
    work_nodes = np.concatenate([update_nodes, boundary_nodes])

    global_to_work = {int(node): pos for pos, node in enumerate(work_nodes)}
    global_to_update = {int(node): pos for pos, node in enumerate(update_nodes)}

    target_pos = []
    source_pos = []
    weights = []

    neighbor_weights = graph.get("neighbor_weights", None)

    for u in update_nodes:
        u = int(u)
        u_pos = global_to_update[u]
        nbs = graph["neighbors"][u]
        if neighbor_weights is None:
            ws = [1.0] * len(nbs)
        else:
            ws = neighbor_weights[u]

        for v, w in zip(nbs, ws):
            v = int(v)
            if v in global_to_work:
                target_pos.append(u_pos)
                source_pos.append(global_to_work[v])
                weights.append(float(w))

    return (
        work_nodes,
        np.array(target_pos, dtype=int),
        np.array(source_pos, dtype=int),
        np.array(weights, dtype=float),
    )


def expected_pairwise_messages_to_local_targets(
    work_beliefs,
    work_observed,
    target_pos,
    source_pos,
    weights,
    n_update,
    pairwise_psi,
    beta,
    unobserved_message_weight=0.10,
):
    """Weighted-mean messages into local update nodes only, with boundary source beliefs frozen."""
    K = work_beliefs.shape[1]
    msg = np.zeros((n_update, K), dtype=float)
    denom = np.zeros(n_update, dtype=float)

    if len(source_pos) == 0 or beta == 0:
        return msg

    rel = node_reliability(
        work_beliefs,
        observed=work_observed,
        unobserved_message_weight=unobserved_message_weight,
    )
    w_eff = weights * rel[source_pos]
    contrib = w_eff[:, None] * (work_beliefs[source_pos] @ pairwise_psi.T)

    np.add.at(msg, target_pos, contrib)
    np.add.at(denom, target_pos, w_eff)

    msg = msg / np.maximum(denom[:, None], 1e-12)
    return beta * msg



def local_mean_field_lookahead(
    candidate,
    label,
    local_nodes,
    beliefs,
    base_phi,
    pairwise_psi,
    y_true,
    observed,
    graph,
    cfg,
    max_iter=None,
):
    """
    Local MFVI lookahead for acquisition.

    Only nodes in S = local_nodes are updated. Boundary nodes just outside S
    are included as fixed message sources. This is much cheaper than running
    a full-graph MFVI simulation for every candidate/label pair.
    """
    if max_iter is None:
        max_iter = cfg.lookahead_iter

    update_nodes, boundary_nodes = local_update_and_boundary_nodes(graph, local_nodes)
    work_nodes, target_pos, source_pos, weights = build_local_directed_message_edges(
        graph=graph,
        update_nodes=update_nodes,
        boundary_nodes=boundary_nodes,
    )

    n_update = len(update_nodes)
    K = beliefs.shape[1]
    work_beliefs = beliefs[work_nodes].copy()
    work_observed = observed[work_nodes].copy()

    sim_y_update = y_true[update_nodes].copy()
    sim_observed_update = work_observed[:n_update].copy()

    # Hypothetical observation of this candidate as this label.
    cand_local_pos = np.where(update_nodes == int(candidate))[0]
    if len(cand_local_pos) == 1:
        pos = int(cand_local_pos[0])
        sim_y_update[pos] = int(label)
        sim_observed_update[pos] = True
        work_observed[pos] = True
        work_beliefs[pos] = one_hot(np.array([int(label)]), K)[0]

    updatable = ~sim_observed_update
    delta = np.inf

    for it in range(max_iter):
        old_update = work_beliefs[:n_update].copy()

        msg = expected_pairwise_messages_to_local_targets(
            work_beliefs=work_beliefs,
            work_observed=work_observed,
            target_pos=target_pos,
            source_pos=source_pos,
            weights=weights,
            n_update=n_update,
            pairwise_psi=pairwise_psi,
            beta=cfg.beta,
            unobserved_message_weight=cfg.unobserved_message_weight,
        )

        energy_update = base_phi[update_nodes] + msg

        if sim_observed_update.any():
            energy_update[sim_observed_update, :] = cfg.clamp_value
            energy_update[sim_observed_update, sim_y_update[sim_observed_update]] = 0.0

        new_update = softmax_neg_energy(energy_update)
        if sim_observed_update.any():
            new_update[sim_observed_update] = one_hot(sim_y_update[sim_observed_update], K)

        work_beliefs[:n_update] = new_update

        if updatable.any():
            delta = float(np.max(np.abs(new_update[updatable] - old_update[updatable])))
        else:
            delta = float(np.max(np.abs(new_update - old_update)))

        if (it + 1) >= cfg.mf_min_iter and delta < cfg.mf_eps:
            break

    return update_nodes, work_beliefs[:n_update].copy(), {
        "iterations": it + 1,
        "delta": float(delta),
        "update_nodes": int(len(update_nodes)),
        "boundary_nodes": int(len(boundary_nodes)),
    }


def acquisition_label_distribution(candidate, beliefs, base_phi, cfg):
    """
    Distribution over the hypothetical label observed at a candidate.

    posterior: use the current CRF/MRF belief q_i(y).
    prior:     use the unary prior p_i(y) = softmax(-phi_i), before spatial updates.
               For DNN-prior runs this is the temperature-scaled DNN prior.
    learned_prior_after_fit: use the posterior until the adaptive unary model
               first fits, then use its current unary probabilities.
    """
    mode = getattr(cfg, "acquisition_expectation", "posterior")
    if mode == "posterior":
        probs = beliefs[int(candidate)].copy()
    elif mode == "prior":
        probs = softmax_neg_energy(base_phi[[int(candidate)]])[0]
    elif mode == "learned_prior_after_fit":
        if np.allclose(base_phi[0], 0.0):
            probs = beliefs[int(candidate)].copy()
        else:
            probs = softmax_neg_energy(base_phi[[int(candidate)]])[0]
    else:
        raise ValueError(
            "acquisition_expectation must be 'posterior', 'prior', or "
            "'learned_prior_after_fit'."
        )

    probs = np.clip(probs, 0.0, 1.0)
    total = probs.sum()
    if total <= 0:
        probs[:] = 1.0 / len(probs)
    else:
        probs = probs / total
    return probs


def local_candidate_score(
    candidate,
    beliefs,
    base_phi,
    pairwise_psi,
    y_true,
    observed,
    eval_mask,
    graph,
    cfg,
    rng,
):
    """Score a candidate by expected entropy reduction in its local field."""
    if cfg.acquisition == "random":
        return float(rng.random()), {"raw_score": np.nan}

    if cfg.acquisition not in {"entropy_change", "abmal"}:
        raise ValueError(
            "acquisition must be 'entropy_change', 'abmal', or 'random'."
        )

    local_nodes = graph_hop_nodes(graph["neighbors"], candidate, cfg.lookahead_hops)
    score_mask = eval_mask[local_nodes] & (~observed[local_nodes])

    if score_mask.sum() == 0:
        return 0.0, {
            "raw_score": 0.0,
            "local_nodes": 0,
            "boundary_nodes": 0,
            "lookahead_hops": int(cfg.lookahead_hops),
            "acquisition_expectation": getattr(cfg, "acquisition_expectation", "posterior"),
        }

    current_entropy_local = entropy(beliefs[local_nodes])
    label_probs = acquisition_label_distribution(candidate, beliefs, base_phi, cfg)
    expected_score = 0.0
    K = beliefs.shape[1]
    last_info = None
    score_positions = np.where(score_mask)[0]

    for label in range(K):
        py = float(label_probs[label])
        if py < 1e-10:
            continue

        _, sim_local_beliefs, info = local_mean_field_lookahead(
            candidate=candidate,
            label=label,
            local_nodes=local_nodes,
            beliefs=beliefs,
            base_phi=base_phi,
            pairwise_psi=pairwise_psi,
            y_true=y_true,
            observed=observed,
            graph=graph,
            cfg=cfg,
            max_iter=cfg.lookahead_iter,
        )
        sim_entropy_local = entropy(sim_local_beliefs)
        last_info = info

        values = current_entropy_local[score_mask] - sim_entropy_local[score_positions]
        expected_score += py * float(values.sum())

    return float(expected_score), {
        "raw_score": float(expected_score),
        "local_nodes": int(score_mask.sum()),
        "boundary_nodes": int(last_info.get("boundary_nodes", 0)) if last_info is not None else 0,
        "lookahead_hops": int(cfg.lookahead_hops),
        "acquisition_expectation": getattr(cfg, "acquisition_expectation", "posterior"),
    }
