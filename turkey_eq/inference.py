from collections import deque

import numpy as np
from scipy.sparse import csr_matrix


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
    if len(graph["edge_i"]) == 0 or beta == 0:
        return np.zeros((n, K), dtype=float)

    upper, lower, adjacency = weighted_message_operators(graph, edge_w, n)
    rel = node_reliability(beliefs, observed, unobserved_message_weight)
    weighted = np.column_stack((beliefs * rel[:, None], rel))
    if np.array_equal(pairwise_psi, pairwise_psi.T):
        incoming = adjacency @ weighted
        numerator = incoming[:, :K] @ pairwise_psi.T
        denominator = incoming[:, K]
    else:
        incoming_upper = upper @ weighted
        incoming_lower = lower @ weighted
        numerator = incoming_upper[:, :K] @ pairwise_psi.T + incoming_lower[:, :K] @ pairwise_psi
        denominator = incoming_upper[:, K] + incoming_lower[:, K]
    return beta * numerator / np.maximum(denominator[:, None], 1e-12)


def weighted_message_operators(graph, edge_w, n):
    """Cache sparse edge operators; changed weights invalidate the cache."""
    edge_w = np.asarray(edge_w, dtype=float)
    cached = graph.get("_weighted_message_operators")
    if (cached is None or cached[0] is not graph["edge_i"]
            or cached[1] is not graph["edge_j"]
            or not np.array_equal(cached[2], edge_w)):
        upper = csr_matrix((edge_w, (graph["edge_i"], graph["edge_j"])), shape=(n, n))
        lower = upper.T.tocsr()
        cached = (graph["edge_i"], graph["edge_j"], edge_w.copy(), upper, lower, upper + lower)
        graph["_weighted_message_operators"] = cached
    return cached[3:]


def neighbor_message_operator(graph):
    """Sparse source weights for the graph's fixed neighbor lists."""
    cached = graph.get("_neighbor_message_operator")
    if cached is None:
        neighbors = graph["neighbors"]
        sizes = np.fromiter((len(row) for row in neighbors), dtype=np.int64)
        indptr = np.r_[0, np.cumsum(sizes)]
        indices = np.concatenate(neighbors).astype(np.int64) if indptr[-1] else np.empty(0, dtype=np.int64)
        weights = graph.get("neighbor_weights")
        data = np.concatenate(weights).astype(float) if weights is not None and indptr[-1] else np.ones(len(indices))
        cached = csr_matrix((data, indices, indptr), shape=(len(neighbors), len(neighbors)))
        graph["_neighbor_message_operator"] = cached
    return cached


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
