from collections import deque

import numpy as np


def graph_hop_nodes(neighbors, source, hops):
    seen = {int(source)}
    queue = deque([(int(source), 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        for neighbor in neighbors[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, depth + 1))
    return np.asarray(sorted(seen), dtype=int)


def one_hot(labels, K):
    out = np.zeros((len(labels), K), dtype=float)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def entropy(beliefs):
    return -(beliefs * np.log(beliefs + 1e-12)).sum(axis=1)


def softmax_neg_energy(energy):
    x = -energy
    x = x - x.max(axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)


def node_reliability(
    beliefs,
    observed=None,
    unobserved_message_weight=0.10,
):
    """Interpolate unobserved reliability between confidence and no weighting.

    ``unobserved_message_weight=0`` uses posterior confidence directly, while
    ``unobserved_message_weight=1`` assigns every unobserved node reliability
    one and therefore disables reliability weighting.
    """
    K = beliefs.shape[1]
    confidence = np.clip(1.0 - entropy(beliefs) / np.log(K), 0.0, 1.0)

    weight = float(unobserved_message_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("unobserved_message_weight must be between zero and one.")
    rel = weight + (1.0 - weight) * confidence
    if observed is not None:
        rel[np.asarray(observed, dtype=bool)] = 1.0
    return rel


def expected_pairwise_messages(
    beliefs,
    pairwise_psi,
    graph,
    edge_w,
    beta,
    observed=None,
    unobserved_message_weight=0.10,
):
    """
    Reliability-weighted mean-field pairwise messages using weighted means only.

    M_i(k) = beta * [sum_j r_j w_ij E_qj[psi(k, z_j)]] / [sum_j r_j w_ij]

    Observed nodes have reliability 1. Unobserved reliability interpolates
    between normalized posterior confidence (λ=0) and uniform weight (λ=1).
    """
    n, K = beliefs.shape
    edge_i = graph["edge_i"]
    edge_j = graph["edge_j"]

    msg = np.zeros((n, K), dtype=float)
    denom = np.zeros(n, dtype=float)

    if len(edge_i) == 0 or beta == 0:
        return msg

    rel = node_reliability(
        beliefs,
        observed=observed,
        unobserved_message_weight=unobserved_message_weight,
    )

    w_j_to_i = edge_w * rel[edge_j]
    contrib_i = w_j_to_i[:, None] * (beliefs[edge_j] @ pairwise_psi.T)
    np.add.at(msg, edge_i, contrib_i)
    np.add.at(denom, edge_i, w_j_to_i)

    w_i_to_j = edge_w * rel[edge_i]
    contrib_j = w_i_to_j[:, None] * (beliefs[edge_i] @ pairwise_psi)
    np.add.at(msg, edge_j, contrib_j)
    np.add.at(denom, edge_j, w_i_to_j)

    msg = msg / np.maximum(denom[:, None], 1e-12)
    return beta * msg


def mean_field_delta_nodes(graph, observed, focus_node=None, hops=3):
    """
    Use a local convergence criterion around the newly observed node.
    A global average delta can be tiny when only a local region is changing.
    """
    n = len(observed)
    if focus_node is None:
        nodes = np.where(~observed)[0]
        if len(nodes) == 0:
            nodes = np.arange(n)
        return nodes

    nodes = graph_hop_nodes(graph["neighbors"], int(focus_node), hops)
    nodes = nodes[~observed[nodes]]
    if len(nodes) == 0:
        nodes = np.where(~observed)[0]
    if len(nodes) == 0:
        nodes = np.arange(n)
    return nodes


def mean_field_inference(
    base_phi,
    pairwise_psi,
    y_true,
    observed,
    graph,
    edge_w,
    cfg,
    init_beliefs=None,
    max_iter=None,
    focus_node=None,
):
    """Synchronous MFVI with weighted-mean incoming messages."""
    n, K = base_phi.shape
    if max_iter is None:
        max_iter = cfg.mf_max_iter

    if init_beliefs is None:
        beliefs = softmax_neg_energy(base_phi)
    else:
        beliefs = init_beliefs.copy()

    if observed.any():
        beliefs[observed] = one_hot(y_true[observed], K)

    delta_nodes = mean_field_delta_nodes(graph, observed, focus_node=focus_node, hops=cfg.local_hops)
    delta = np.inf

    for it in range(max_iter):
        old = beliefs.copy()

        msg = expected_pairwise_messages(
            old,
            pairwise_psi,
            graph,
            edge_w,
            beta=cfg.beta,
            observed=observed,
            unobserved_message_weight=cfg.unobserved_message_weight,
        )
        energy = base_phi + msg

        if observed.any():
            energy[observed, :] = cfg.clamp_value
            energy[observed, y_true[observed]] = 0.0

        beliefs = softmax_neg_energy(energy)
        if observed.any():
            beliefs[observed] = one_hot(y_true[observed], K)

        delta = float(np.max(np.abs(beliefs[delta_nodes] - old[delta_nodes])))
        if (it + 1) >= cfg.mf_min_iter and delta < cfg.mf_eps:
            break

    return beliefs, {
        "iterations": it + 1,
        "delta": float(delta),
        "delta_nodes": int(len(delta_nodes)),
    }
