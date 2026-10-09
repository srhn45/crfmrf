from dataclasses import dataclass, replace
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

from checkpoints import TrialCheckpoints, import_legacy_gp_trial
from inference import entropy, graph_hop_nodes, one_hot
from metrics import compute_metrics, summarize_history
from routing import (
    grid_candidate_nodes,
    nearest_available_node,
    node_cell_keys,
    reserved_nodes_for_other_agents,
    sample_acquisition_pool,
    solve_open_tsp,
)
from simulation import advance_agents, choose_spread_initial_nodes, total_agent_distance

GP_IMPLEMENTATION_VERSION = "2"


def _as_feature_matrix(values, name):
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must have at least one feature column.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values.")
    return matrix


def _weighted_squared_difference_sums(features, weights):
    """Sum ``weights[i, j] * (x[i] - x[j])**2`` for every feature.

    ``weights`` is symmetric for the GP marginal-likelihood gradients. This
    identity avoids materializing an ``n × n × d`` distance tensor.
    """
    features = _as_feature_matrix(features, "features")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(features), len(features)):
        raise ValueError("weights must be square and match the feature rows.")
    row_sums = weights.sum(axis=1)
    weighted_features = weights @ features
    return 2.0 * (
        np.square(features).T @ row_sums
        - np.sum(features * weighted_features, axis=0)
    )


def _randomized_argmax(values, rng):
    """Choose uniformly among tied maxima to avoid row-order acquisition bias."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Acquisition scores must be a nonempty finite vector.")
    maximum = values.max()
    tied = np.flatnonzero(np.isclose(values, maximum, rtol=1e-12, atol=1e-14))
    return int(rng.choice(tied))


def prepare_gp_features(values):
    """Impute features and standardize continuous columns without amplifying rare indicators."""
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("values must contain at least one building and one feature.")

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
    # Standardizing a rare one-hot value by its small standard deviation can
    # make otherwise similar buildings nearly uncorrelated under the kernel.
    binary = np.all((matrix == 0.0) | (matrix == 1.0), axis=0)
    scale[binary] = 1.0
    return (matrix - center) / scale


def _default_hyperparameter_refit_interval(
    acquisition_policy, cfg, abmal_candidate_batch_size
):
    """Use the update cadence of each acquisition policy by default."""
    if acquisition_policy == "entropy":
        interval = getattr(cfg, "route_batch_size", 1)
    elif acquisition_policy == "mi_alk":
        interval = 1
    elif acquisition_policy == "abmal":
        interval = abmal_candidate_batch_size
    else:
        raise ValueError(f"Unknown GP acquisition policy: {acquisition_policy!r}")
    interval = int(interval)
    if interval < 1:
        raise ValueError("The policy refit interval must be positive.")
    return interval


def _rank_one_posterior_update(
    gp, kernel_inputs, node, label, previous_mean, previous_variance, previous_projection
):
    """Update the full-field posterior after one label without refitting the kernel."""
    cross = gp.kernel(kernel_inputs, kernel_inputs[[int(node)]])[:, 0]
    if previous_projection.shape[0]:
        cross -= previous_projection.T @ previous_projection[:, int(node)]

    cholesky_diagonal = float(gp.cholesky[-1, -1])
    denominator = cholesky_diagonal ** 2
    mean = previous_mean + cross * (float(label) - previous_mean[int(node)]) / denominator
    variance = np.maximum(
        previous_variance - np.square(cross) / denominator,
        gp.jitter,
    )
    projection = np.vstack([previous_projection, cross / cholesky_diagonal])
    return mean, variance, projection


@dataclass(frozen=True)
class SquaredExponentialKernel:
    """Squared-exponential covariance with isotropic or ARD length scales.

    k(x, x') = sigma_f^2 exp[-0.5 (x - x')^T M (x - x')]

    ``signal_variance`` is sigma_f^2. A scalar ``length_scale`` gives the
    isotropic kernel M = l^-2 I. A vector gives the ARD kernel
    M = diag(l_1^-2, ..., l_d^-2).
    """

    signal_variance: float = 1.0
    length_scale: float | tuple[float, ...] | np.ndarray = 1.0

    def __post_init__(self):
        signal_variance = float(self.signal_variance)
        length_scale = np.asarray(self.length_scale, dtype=float)
        if not np.isfinite(signal_variance) or signal_variance <= 0:
            raise ValueError("signal_variance must be finite and positive.")
        if length_scale.ndim > 1 or length_scale.size == 0:
            raise ValueError("length_scale must be a positive scalar or vector.")
        if not np.all(np.isfinite(length_scale)) or np.any(length_scale <= 0):
            raise ValueError("length_scale must contain finite positive values.")

    def length_scales(self, n_features):
        values = np.asarray(self.length_scale, dtype=float).reshape(-1)
        if values.size == 1:
            return np.full(int(n_features), values.item(), dtype=float)
        if values.size != int(n_features):
            raise ValueError(
                f"ARD length_scale has {values.size} entries for "
                f"{n_features} input features."
            )
        return values

    def precision_matrix(self, n_features):
        """Return M, the diagonal inverse-squared length-scale matrix."""
        scales = self.length_scales(n_features)
        return np.diag(1.0 / np.square(scales))

    def __call__(self, X, Y=None):
        X = _as_feature_matrix(X, "X")
        same_inputs = Y is None
        Y = X if same_inputs else _as_feature_matrix(Y, "Y")
        if X.shape[1] != Y.shape[1]:
            raise ValueError("X and Y must have the same number of features.")

        scales = self.length_scales(X.shape[1])
        X_scaled = X / scales
        Y_scaled = Y / scales
        squared_distance = (
            np.sum(np.square(X_scaled), axis=1)[:, None]
            + np.sum(np.square(Y_scaled), axis=1)[None, :]
            - 2.0 * X_scaled @ Y_scaled.T
        )
        squared_distance = np.maximum(squared_distance, 0.0)
        covariance = float(self.signal_variance) * np.exp(
            -0.5 * squared_distance
        )
        if same_inputs:
            np.fill_diagonal(covariance, float(self.signal_variance))
        return covariance

    def diagonal(self, X):
        """Return k(x_i, x_i) without constructing a covariance matrix."""
        X = _as_feature_matrix(X, "X")
        self.length_scales(X.shape[1])
        return np.full(len(X), float(self.signal_variance), dtype=float)

    def correlation_radius(self, epsilon):
        """Scaled distance at which k(x, x') / k(x, x) equals epsilon."""
        return np.inf if epsilon == 0 else float(np.sqrt(-2.0 * np.log(epsilon)))


@dataclass(frozen=True)
class RationalQuadraticKernel(SquaredExponentialKernel):
    """RQ covariance: sigma_f² [1 + sum((x_j-x'_j)²/l_j²)/(2 alpha)]^-alpha."""

    alpha: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive.")

    def __call__(self, X, Y=None):
        X = _as_feature_matrix(X, "X")
        same_inputs = Y is None
        Y = X if same_inputs else _as_feature_matrix(Y, "Y")
        if X.shape[1] != Y.shape[1]:
            raise ValueError("X and Y must have the same number of features.")
        scales = self.length_scales(X.shape[1])
        xs, ys = X / scales, Y / scales
        distance = np.maximum(
            np.square(xs).sum(1)[:, None] + np.square(ys).sum(1)[None, :]
            - 2.0 * xs @ ys.T, 0.0,
        )
        covariance = float(self.signal_variance) * np.exp(
            -self.alpha * np.log1p(distance / (2.0 * self.alpha))
        )
        if same_inputs:
            np.fill_diagonal(covariance, float(self.signal_variance))
        return covariance

    def correlation_radius(self, epsilon):
        if epsilon == 0:
            return np.inf
        exponent = -np.log(epsilon) / self.alpha
        if exponent > np.log(np.finfo(float).max) - 4:
            return np.inf
        return float(np.sqrt(2.0 * self.alpha * np.expm1(exponent)))


def squared_exponential_kernel(
    X,
    Y=None,
    *,
    signal_variance=1.0,
    length_scale=1.0,
):
    """Functional interface for :class:`SquaredExponentialKernel`."""
    return SquaredExponentialKernel(
        signal_variance=signal_variance,
        length_scale=length_scale,
    )(X, Y)


def build_radius_neighbor_graph(coords_m, radius_m):
    """Build the neighbor lists needed by local GP acquisition."""
    coords_m = _as_feature_matrix(coords_m, "coords_m")
    if radius_m <= 0:
        raise ValueError("radius_m must be positive.")

    neighbors = [[] for _ in range(len(coords_m))]
    for left, right in cKDTree(coords_m).query_pairs(float(radius_m)):
        neighbors[left].append(int(right))
        neighbors[right].append(int(left))
    return {
        "neighbors": [np.asarray(nodes, dtype=int) for nodes in neighbors],
    }


def ordinal_gaussian_probabilities(mean, variance, n_classes):
    """Discretize Gaussian predictions on the original ordinal-label scale."""
    mean = np.asarray(mean, dtype=float).reshape(-1)
    variance = np.asarray(variance, dtype=float).reshape(-1)
    if mean.shape != variance.shape:
        raise ValueError("mean and variance must have the same shape.")
    if int(n_classes) < 2:
        raise ValueError("n_classes must be at least two.")

    standard_deviation = np.sqrt(np.maximum(variance, 1e-12))
    boundaries = np.arange(int(n_classes) - 1, dtype=float) + 0.5
    cumulative = ndtr(
        (boundaries[None, :] - mean[:, None])
        / standard_deviation[:, None]
    )
    probabilities = np.empty((len(mean), int(n_classes)), dtype=float)
    probabilities[:, 0] = cumulative[:, 0]
    if n_classes > 2:
        probabilities[:, 1:-1] = np.diff(cumulative, axis=1)
    probabilities[:, -1] = 1.0 - cumulative[:, -1]
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


class OrdinalGaussianProcess:
    """Exact zero-mean GP over centered ordinal damage labels."""

    def __init__(
        self,
        kernel,
        n_classes,
        noise_variance=0.25,
        jitter=1e-8,
    ):
        if noise_variance <= 0 or jitter <= 0:
            raise ValueError("noise_variance and jitter must be positive.")
        self.kernel = kernel
        self.n_classes = int(n_classes)
        self.noise_variance = float(noise_variance)
        self.jitter = float(jitter)
        self.target_offset = 0.5 * (self.n_classes - 1)
        self.X_train = np.empty((0, 0), dtype=float)
        self.labels_train = np.empty(0, dtype=int)
        self.y_train = np.empty(0, dtype=float)
        self.cholesky = np.empty((0, 0), dtype=float)
        self.alpha = np.empty(0, dtype=float)

    @property
    def n_observations(self):
        return len(self.y_train)

    def fit(self, X, labels):
        """Fit the initial GP posterior in one Cholesky factorization."""
        X = _as_feature_matrix(X, "X")
        labels = np.asarray(labels, dtype=int).reshape(-1)
        if len(X) != len(labels):
            raise ValueError("X and labels must have the same length.")
        if len(labels) == 0:
            self.X_train = np.empty((0, X.shape[1]), dtype=float)
            self.labels_train = np.empty(0, dtype=int)
            self.y_train = np.empty(0, dtype=float)
            self.cholesky = np.empty((0, 0), dtype=float)
            self.alpha = np.empty(0, dtype=float)
            return self
        if np.any((labels < 0) | (labels >= self.n_classes)):
            raise ValueError("labels contain a value outside the class range.")

        covariance = self.kernel(X)
        covariance.flat[:: len(X) + 1] += (
            self.noise_variance + self.jitter
        )
        self.X_train = X.copy()
        self.labels_train = labels.copy()
        self.y_train = labels.astype(float) - self.target_offset
        self.cholesky = np.linalg.cholesky(covariance)
        solved = solve_triangular(
            self.cholesky,
            self.y_train,
            lower=True,
            check_finite=False,
        )
        self.alpha = solve_triangular(
            self.cholesky.T,
            solved,
            lower=False,
            check_finite=False,
        )
        return self

    def add_observation(self, x, label):
        x = _as_feature_matrix(np.asarray(x, dtype=float).reshape(1, -1), "x")
        label = int(label)
        if not 0 <= label < self.n_classes:
            raise ValueError("label is outside the configured class range.")

        if self.n_observations == 0:
            self.X_train = x.copy()
            diagonal = (
                float(self.kernel.diagonal(x)[0])
                + self.noise_variance
                + self.jitter
            )
            self.cholesky = np.array([[np.sqrt(diagonal)]], dtype=float)
            self.alpha = np.array([
                (float(label) - self.target_offset) / diagonal
            ])
        else:
            if x.shape[1] != self.X_train.shape[1]:
                raise ValueError("Observation feature dimension changed.")
            covariance = self.kernel(self.X_train, x).reshape(-1)
            previous_alpha = self.alpha
            projected = solve_triangular(
                self.cholesky,
                covariance,
                lower=True,
                check_finite=False,
            )
            diagonal = (
                float(self.kernel.diagonal(x)[0])
                + self.noise_variance
                + self.jitter
                - float(projected @ projected)
            )
            diagonal = max(diagonal, self.jitter)
            old_n = self.n_observations
            expanded = np.zeros((old_n + 1, old_n + 1), dtype=float)
            expanded[:old_n, :old_n] = self.cholesky
            expanded[old_n, :old_n] = projected
            expanded[old_n, old_n] = np.sqrt(diagonal)
            self.cholesky = expanded
            self.X_train = np.vstack([self.X_train, x])
            inverse_cross = solve_triangular(
                self.cholesky[:-1, :-1].T,
                projected,
                lower=False,
                check_finite=False,
            )

            target = float(label) - self.target_offset
            residual = target - float(covariance @ previous_alpha)
            innovation = residual / diagonal
            self.alpha = np.append(
                previous_alpha - inverse_cross * innovation,
                innovation,
            )

        self.y_train = np.append(self.y_train, float(label) - self.target_offset)
        self.labels_train = np.append(self.labels_train, label)

    def optimize_hyperparameters(self, *, ard=True, maxiter=25):
        """Fit kernel, shape (RQ), and noise parameters by marginal likelihood."""
        if not isinstance(self.kernel, SquaredExponentialKernel):
            raise TypeError(
                "Hyperparameter optimization requires an SE or RQ kernel."
            )
        if self.n_observations < 2:
            return {"optimized": False, "reason": "fewer_than_two_labels"}

        X = self.X_train
        y = self.y_train
        n, n_features = X.shape
        initial_lengths = self.kernel.length_scales(n_features)
        if not ard:
            initial_lengths = np.array([float(np.exp(np.log(initial_lengths).mean()))])

        is_rq = isinstance(self.kernel, RationalQuadraticKernel)
        n_lengths = len(initial_lengths)
        initial = np.log(np.concatenate([
            [float(self.kernel.signal_variance)],
            initial_lengths,
            [float(self.kernel.alpha)] if is_rq else [],
            [float(self.noise_variance)],
        ]))
        bounds = [
            (np.log(1e-4), np.log(1e3)),
            *[(np.log(1e-3), np.log(1e3))] * n_lengths,
            *([(np.log(1e-3), np.log(1e3))] if is_rq else []),
            (np.log(1e-6), np.log(1e2)),
        ]

        identity = np.eye(n)

        def objective(log_parameters):
            signal_variance = float(np.exp(log_parameters[0]))
            optimized_lengths = np.exp(log_parameters[1:1 + n_lengths])
            lengths = (
                optimized_lengths
                if ard
                else np.full(n_features, optimized_lengths[0], dtype=float)
            )
            noise_variance = float(np.exp(log_parameters[-1]))
            scaled_features = X / lengths
            scaled_squared_distance = np.maximum(
                np.square(scaled_features).sum(axis=1)[:, None]
                + np.square(scaled_features).sum(axis=1)[None, :]
                - 2.0 * scaled_features @ scaled_features.T,
                0.0,
            )
            if is_rq:
                shape = float(np.exp(log_parameters[-2]))
                q = 1.0 + scaled_squared_distance / (2.0 * shape)
                signal_covariance = signal_variance * np.exp(-shape * np.log(q))
                length_derivative_factor = signal_covariance / q
            else:
                signal_covariance = signal_variance * np.exp(-0.5 * scaled_squared_distance)
                length_derivative_factor = signal_covariance
            covariance = signal_covariance + (
                noise_variance + self.jitter
            ) * identity
            try:
                cholesky = np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                return 1e30, np.zeros_like(log_parameters)

            solved = solve_triangular(
                cholesky, y, lower=True, check_finite=False
            )
            alpha = solve_triangular(
                cholesky.T, solved, lower=False, check_finite=False
            )
            negative_log_likelihood = (
                0.5 * float(y @ alpha)
                + float(np.log(np.diag(cholesky)).sum())
                + 0.5 * n * np.log(2.0 * np.pi)
            )
            inverse_lower = solve_triangular(
                cholesky,
                identity,
                lower=True,
                check_finite=False,
            )
            inverse_covariance = inverse_lower.T @ inverse_lower
            common = inverse_covariance - np.outer(alpha, alpha)

            gradient = [0.5 * float(np.sum(common * signal_covariance))]
            if ard:
                weighted_kernel = common * length_derivative_factor
                length_gradient = _weighted_squared_difference_sums(
                    X, weighted_kernel
                ) / np.square(lengths)
                gradient.extend((0.5 * length_gradient).tolist())
            else:
                derivative = length_derivative_factor * scaled_squared_distance
                gradient.append(0.5 * float(np.sum(common * derivative)))
            if is_rq:
                derivative = signal_covariance * shape * (-np.log(q) + (q - 1.0) / q)
                gradient.append(0.5 * float(np.sum(common * derivative)))
            gradient.append(
                0.5 * noise_variance * float(np.trace(common))
            )
            return negative_log_likelihood, np.asarray(gradient, dtype=float)

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-8},
        )
        initial_value = objective(initial)[0]
        if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
            return {"optimized": False, "reason": "nonfinite_optimizer_result"}

        if result.fun > initial_value + 1e-8:
            return {"optimized": False, "reason": "likelihood_did_not_improve"}
        signal_variance = float(np.exp(result.x[0]))
        optimized_lengths = np.exp(result.x[1:1 + n_lengths])
        length_scale = (
            optimized_lengths
            if ard
            else float(optimized_lengths[0])
        )
        self.kernel = type(self.kernel)(
            signal_variance=signal_variance,
            length_scale=length_scale,
            **({"alpha": float(np.exp(result.x[-2]))} if is_rq else {}),
        )
        self.noise_variance = float(np.exp(result.x[-1]))

        covariance = self.kernel(self.X_train)
        covariance.flat[:: n + 1] += self.noise_variance + self.jitter
        self.cholesky = np.linalg.cholesky(covariance)
        solved = solve_triangular(
            self.cholesky,
            self.y_train,
            lower=True,
            check_finite=False,
        )
        self.alpha = solve_triangular(
            self.cholesky.T,
            solved,
            lower=False,
            check_finite=False,
        )
        return {
            "optimized": True,
            "success": bool(result.success),
            "iterations": int(result.nit),
            "negative_log_marginal_likelihood": float(result.fun),
        }

    def posterior(self, X, return_projection=False):
        X = _as_feature_matrix(X, "X")
        prior_variance = self.kernel.diagonal(X)
        if self.n_observations == 0:
            mean = np.full(len(X), self.target_offset, dtype=float)
            variance = prior_variance
            projection = np.empty((0, len(X)), dtype=float)
        else:
            cross_covariance = self.kernel(self.X_train, X)
            projection = solve_triangular(
                self.cholesky,
                cross_covariance,
                lower=True,
                check_finite=False,
            )
            mean = self.target_offset + cross_covariance.T @ self.alpha
            variance = prior_variance - np.sum(np.square(projection), axis=0)
        variance = np.maximum(variance, self.jitter)
        if return_projection:
            return mean, variance, projection
        return mean, variance

    def posterior_covariance(self, X):
        """Return the latent covariance after conditioning on observed labels."""
        X = _as_feature_matrix(X, "X")
        covariance = self.kernel(X)
        if self.n_observations:
            cross_covariance = self.kernel(self.X_train, X)
            projection = solve_triangular(
                self.cholesky,
                cross_covariance,
                lower=True,
                check_finite=False,
            )
            covariance = covariance - projection.T @ projection
        covariance = 0.5 * (covariance + covariance.T)
        covariance.flat[:: len(X) + 1] = np.maximum(
            np.diag(covariance), self.jitter
        )
        return covariance

    def class_probabilities(self, X, include_observation_noise=False):
        mean, variance = self.posterior(X)
        if include_observation_noise:
            variance = variance + self.noise_variance
        return ordinal_gaussian_probabilities(
            mean,
            variance,
            self.n_classes,
        )


def local_mutual_information_weights(
    candidate_nodes,
    kernel_inputs,
    observed,
    eligible_mask,
    posterior_variance,
    gp,
    *,
    epsilon=0.90,
    max_neighbors=250,
):
    """MI-ALK: Var(f_x | labeled) / Var(f_x | local unlabeled complement)."""
    candidate_nodes = np.asarray(candidate_nodes, dtype=int)
    kernel_inputs = _as_feature_matrix(kernel_inputs, "kernel_inputs")
    observed = np.asarray(observed, dtype=bool)
    eligible_mask = np.asarray(eligible_mask, dtype=bool)
    max_neighbors = int(max_neighbors)
    epsilon = float(epsilon)
    if not 0.0 <= epsilon < 1.0 or max_neighbors < 1:
        raise ValueError("Require 0 <= epsilon < 1 and max_neighbors >= 1.")
    unlabeled = np.flatnonzero(eligible_mask & ~observed)
    if not np.all(np.isin(candidate_nodes, unlabeled)):
        raise ValueError("Candidates must be eligible and unobserved.")
    scales = gp.kernel.length_scales(kernel_inputs.shape[1])
    tree = cKDTree(kernel_inputs[unlabeled] / scales)
    radius = gp.kernel.correlation_radius(epsilon)
    weights = np.empty(len(candidate_nodes), dtype=float)

    for position, node in enumerate(candidate_nodes):
        # MI-ALK Algorithm 2: condition the denominator on local unlabeled nodes.
        prior_variance = float(gp.kernel.diagonal(kernel_inputs[[node]])[0])
        conditional_variance = prior_variance
        positions = tree.query_ball_point(kernel_inputs[node] / scales, radius)
        local_nodes = unlabeled[np.asarray(positions, dtype=int)]
        local_nodes = local_nodes[local_nodes != node]
        if len(local_nodes):
            cross = gp.kernel(kernel_inputs[[node]], kernel_inputs[local_nodes])[0]
            if len(local_nodes) > max_neighbors:
                keep = np.argsort(-cross, kind="stable")[:max_neighbors]
                local_nodes, cross = local_nodes[keep], cross[keep]
            covariance = gp.kernel(kernel_inputs[local_nodes])
            covariance.flat[:: len(local_nodes) + 1] += gp.noise_variance + gp.jitter
            factor = np.linalg.cholesky(covariance)
            projected = solve_triangular(factor, cross, lower=True, check_finite=False)
            conditional_variance = max(prior_variance - float(projected @ projected), gp.jitter)
        weights[position] = max(float(posterior_variance[node]) / conditional_variance, gp.jitter)
    return weights


def global_mutual_information_weights(
    candidate_nodes,
    kernel_inputs,
    posterior_variance,
    gp,
    observed=None,
    eligible_mask=None,
):
    """Exact A-BMAL Eq. (18), using the entire unlabeled complement.

    One Cholesky factorization and blocked inverse-diagonal solves avoid
    separately factorizing a complement matrix for every candidate. No
    local-neighbor approximation or building subsampling is used.
    """
    candidate_nodes = np.asarray(candidate_nodes, dtype=int)
    kernel_inputs = _as_feature_matrix(kernel_inputs, "kernel_inputs")
    if not len(candidate_nodes):
        return np.empty(0, dtype=float)
    if observed is None and eligible_mask is None:
        unlabeled = candidate_nodes
    else:
        if observed is None:
            observed = np.zeros(len(kernel_inputs), dtype=bool)
        if eligible_mask is None:
            eligible_mask = np.ones(len(kernel_inputs), dtype=bool)
        unlabeled = np.flatnonzero(np.asarray(eligible_mask, dtype=bool) & ~np.asarray(observed, dtype=bool))
    if not np.all(np.isin(candidate_nodes, unlabeled)):
        raise ValueError("Candidates must be eligible and unobserved.")

    n = len(unlabeled)
    covariance = gp.kernel(kernel_inputs[unlabeled])
    diagonal_noise = gp.noise_variance + gp.jitter
    covariance.flat[:: n + 1] += diagonal_noise
    factor = np.linalg.cholesky(covariance)
    del covariance
    precision_diagonal = np.empty(n, dtype=float)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        identity_columns = np.zeros((n, stop - start))
        identity_columns[np.arange(start, stop), np.arange(stop - start)] = 1.0
        solved = solve_triangular(factor, identity_columns, lower=True, check_finite=False)
        precision_diagonal[start:stop] = np.sum(solved * solved, axis=0)
    conditional_variance = np.maximum(1.0 / precision_diagonal - diagonal_noise, gp.jitter)
    index_by_node = {int(node): i for i, node in enumerate(unlabeled)}
    denominator = conditional_variance[[index_by_node[int(node)] for node in candidate_nodes]]
    return np.maximum(np.asarray(posterior_variance)[candidate_nodes] / denominator, gp.jitter)


def weighted_batch_medoids(
    candidate_nodes,
    kernel_inputs,
    weights,
    n_clusters,
    random_state,
):
    """Weighted k-means followed by nearest distinct unlabeled candidates."""
    candidate_nodes = np.asarray(candidate_nodes, dtype=int)
    weights = np.asarray(weights, dtype=float)
    if len(candidate_nodes) == 0:
        return np.empty(0, dtype=int)

    n_clusters = min(int(n_clusters), len(candidate_nodes))
    if n_clusters < 1:
        return np.empty(0, dtype=int)
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.maximum(weights, 1e-12)
    weights /= weights.mean()
    candidate_inputs = kernel_inputs[candidate_nodes]
    clustering = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        random_state=int(random_state),
    ).fit(candidate_inputs, sample_weight=weights)

    squared_distances = np.sum(
        np.square(
            clustering.cluster_centers_[:, None, :]
            - candidate_inputs[None, :, :]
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


def gp_expected_entropy_reduction(
    candidate,
    local_nodes,
    kernel_inputs,
    observed,
    eval_mask,
    beliefs,
    posterior_mean,
    posterior_variance,
    posterior_projection,
    gp,
    label_probabilities=None,
):
    """Expected local entropy reduction from one hypothetical GP observation."""
    local_nodes = np.asarray(local_nodes, dtype=int)
    score_mask = eval_mask[local_nodes] & (~observed[local_nodes])
    if not score_mask.any():
        return 0.0, {"raw_score": 0.0, "local_nodes": 0}

    candidate = int(candidate)
    prior_cross = gp.kernel(
        kernel_inputs[local_nodes], kernel_inputs[[candidate]]
    )[:, 0]
    if gp.n_observations:
        posterior_cross = prior_cross - (
            posterior_projection[:, local_nodes].T
            @ posterior_projection[:, candidate]
        )
    else:
        posterior_cross = prior_cross

    denominator = posterior_variance[candidate] + gp.noise_variance
    updated_variance = posterior_variance[local_nodes] - (
        np.square(posterior_cross) / denominator
    )
    updated_variance = np.maximum(updated_variance, gp.jitter)
    if label_probabilities is None:
        label_probabilities = beliefs[candidate]
    label_probabilities = np.asarray(label_probabilities, dtype=float)
    if (
        label_probabilities.shape != (gp.n_classes,)
        or not np.isfinite(label_probabilities).all()
        or np.any(label_probabilities < 0)
        or not np.isclose(label_probabilities.sum(), 1.0)
    ):
        raise ValueError("Hypothetical-label probabilities must form a class distribution.")

    current_entropy = entropy(beliefs[local_nodes])
    score_positions = np.where(score_mask)[0]
    candidate_position = np.where(local_nodes == candidate)[0]
    expected_score = 0.0
    for label, label_probability in enumerate(label_probabilities):
        if label_probability < 1e-12:
            continue
        updated_mean = posterior_mean[local_nodes] + (
            posterior_cross
            * (float(label) - posterior_mean[candidate])
            / denominator
        )
        updated_probabilities = ordinal_gaussian_probabilities(
            updated_mean,
            updated_variance,
            gp.n_classes,
        )
        if len(candidate_position):
            updated_probabilities[candidate_position[0]] = one_hot(
                np.array([label]),
                gp.n_classes,
            )[0]
        updated_entropy = entropy(updated_probabilities)
        reduction = (
            current_entropy[score_mask]
            - updated_entropy[score_positions]
        ).sum()
        expected_score += float(label_probability) * float(reduction)

    return float(expected_score), {
        "raw_score": float(expected_score),
        "local_nodes": int(score_mask.sum()),
    }


def plan_gp_agent_route(
    agent_id,
    agents,
    beliefs,
    posterior_mean,
    posterior_variance,
    posterior_projection,
    gp,
    observed,
    eval_mask,
    eligible_mask,
    graph,
    coords_m,
    kernel_inputs,
    cfg,
    acquisition_policy="entropy",
    mi_epsilon=0.90,
    mi_max_neighbors=250,
    abmal_candidate_batch_size=30,
    rng=None,
    acquisition_prior=None,
):
    acquisition_policy = {"ours": "entropy"}.get(acquisition_policy, acquisition_policy)
    if rng is None:
        rng = np.random.default_rng(cfg.seed + int(observed.sum()))
    expectation = getattr(cfg, "acquisition_expectation", "posterior")
    if acquisition_policy == "entropy":
        if expectation not in {"prior", "posterior"}:
            raise ValueError("GP acquisition_expectation must be 'prior' or 'posterior'.")
        if expectation == "prior" and (
            acquisition_prior is None or np.shape(acquisition_prior) != np.shape(beliefs)
        ):
            raise ValueError("Prior-weighted GP acquisition requires the initial class probabilities.")
    agent = agents[agent_id]
    reserved = reserved_nodes_for_other_agents(
        agents,
        agent_id,
        observed,
        eligible_mask,
    )
    available = eligible_mask & (~observed)
    if len(reserved):
        available[np.asarray(reserved, dtype=int)] = False
    if acquisition_policy == "entropy":
        candidates = grid_candidate_nodes(
            coords_m,
            beliefs,
            observed,
            eligible_mask,
            agent["pos"],
            reserved,
            cfg,
        )
    elif acquisition_policy in {"mi_alk", "abmal"}:
        candidates = sample_acquisition_pool(
            available, getattr(cfg, "external_acquisition_pool_size", None), rng
        )
    else:
        raise ValueError(
            "acquisition_policy must be 'entropy', 'mi_alk', or 'abmal'."
        )
    if len(candidates) == 0:
        fallback = nearest_available_node(
            coords_m,
            observed,
            eligible_mask,
            agent["pos"],
            reserved_nodes=reserved,
        )
        if fallback is None:
            return [], pd.DataFrame()
        return [fallback], pd.DataFrame([{
            "node": fallback,
            "score": np.nan,
            "fallback": True,
            "cell": node_cell_keys(coords_m, cfg.grid_size_m)[fallback],
        }])

    pool_size = getattr(cfg, "external_acquisition_pool_size", None)
    mi_eligible = eligible_mask
    if acquisition_policy in {"mi_alk", "abmal"} and pool_size is not None:
        # Bound the conditioning set too: candidate-only sampling leaves A-BMAL cubic in N.
        mi_eligible = np.zeros(len(eligible_mask), dtype=bool)
        mi_eligible[candidates] = True
    pool_info = {
        "n_available": int(available.sum()),
        "n_candidates": len(candidates),
        "mi_reference_size": int((mi_eligible & ~observed).sum()),
    }
    if acquisition_policy in {"mi_alk", "abmal"} and pool_size is not None:
        if len(candidates) > pool_size or pool_info["mi_reference_size"] > pool_size:
            raise RuntimeError("The MI candidate or unknown reference set exceeded its pool limit.")
    cell_keys = node_cell_keys(coords_m, cfg.grid_size_m)
    if (
        acquisition_policy == "abmal"
        and gp.n_observations == 0
        and not observed.any()
    ):
        batch_size = min(int(abmal_candidate_batch_size), len(candidates))
        selected = np.asarray(
            rng.choice(candidates, size=batch_size, replace=False),
            dtype=int,
        )
        route = solve_open_tsp(
            agent["pos"],
            selected,
            coords_m,
            max_exact_route_batch=cfg.max_exact_route_batch,
        )
        return route, pd.DataFrame({
            "node": selected,
            "score": np.nan,
            "fallback": False,
            "cell": [cell_keys[int(node)] for node in selected],
            "selected_for_route": np.isin(selected, route),
            "acquisition_policy": "abmal",
            "acquisition_phase": "random_initialization",
            **pool_info,
        })

    if acquisition_policy in {"mi_alk", "abmal"}:
        if acquisition_policy == "mi_alk":
            weights = local_mutual_information_weights(
                candidates,
                kernel_inputs,
                observed,
                mi_eligible,
                posterior_variance,
                gp,
                epsilon=mi_epsilon,
                max_neighbors=mi_max_neighbors,
            )
        else:
            weights = global_mutual_information_weights(
                candidates,
                kernel_inputs,
                posterior_variance,
                gp,
                observed=observed,
                eligible_mask=mi_eligible,
            )
        score_by_node = dict(zip(map(int, candidates), map(float, weights)))

        if acquisition_policy == "mi_alk":
            selected = np.asarray(
                [int(candidates[_randomized_argmax(weights, rng)])], dtype=int
            )
            diagnostic_nodes = candidates[
                np.argsort(weights)[-min(20, len(candidates)):][::-1]
            ]
        else:
            medoids = weighted_batch_medoids(
                candidates,
                kernel_inputs,
                weights,
                abmal_candidate_batch_size,
                random_state=cfg.seed + int(observed.sum()),
            )
            selected = medoids
            diagnostic_nodes = medoids

        route = solve_open_tsp(
            agent["pos"], selected, coords_m,
            max_exact_route_batch=cfg.max_exact_route_batch,
        )
        candidates_frame = pd.DataFrame({
            "node": diagnostic_nodes,
            "score": [score_by_node[int(node)] for node in diagnostic_nodes],
            "fallback": False,
            "cell": [cell_keys[int(node)] for node in diagnostic_nodes],
            "selected_for_route": np.isin(diagnostic_nodes, selected),
            "acquisition_policy": acquisition_policy,
            "acquisition_phase": "scored",
            **pool_info,
        })
        return route, candidates_frame

    rows = []
    for node in candidates:
        local_nodes = graph_hop_nodes(
            graph["neighbors"],
            int(node),
            cfg.lookahead_hops,
        )
        score, info = gp_expected_entropy_reduction(
            node,
            local_nodes,
            kernel_inputs,
            observed,
            eval_mask,
            beliefs,
            posterior_mean,
            posterior_variance,
            posterior_projection,
            gp,
            label_probabilities=(
                acquisition_prior[node] if expectation == "prior" else beliefs[node]
            ),
        )
        info["acquisition_expectation"] = expectation
        rows.append({
            "node": int(node),
            "score": score,
            "fallback": False,
            "cell": cell_keys[node],
            **info,
            "n_available": int(available.sum()),
            "n_candidates": len(candidates),
        })

    candidates_frame = pd.DataFrame(rows)
    candidates_frame["_tie_break"] = rng.random(len(candidates_frame))
    candidates_frame = candidates_frame.sort_values(
        ["score", "_tie_break"], ascending=[False, False]
    ).drop(columns="_tie_break")
    selected = candidates_frame.head(cfg.route_batch_size)["node"].to_numpy(
        dtype=int
    )
    route = solve_open_tsp(
        agent["pos"],
        selected,
        coords_m,
        max_exact_route_batch=cfg.max_exact_route_batch,
    )
    return route, candidates_frame


def run_gp_sampling_simulation(
    coords_m,
    y_true,
    graph,
    cfg,
    kernel,
    kernel_inputs=None,
    noise_variance=0.25,
    initial_train_inputs=None,
    initial_train_labels=None,
    n_classes=None,
    eligible_mask=None,
    eval_mask=None,
    seed=None,
    run_name="gp_entropy",
    acquisition_policy="entropy",
    mi_epsilon=0.90,
    mi_max_neighbors=250,
    abmal_candidate_batch_size=30,
    optimize_hyperparameters=True,
    hyperparameter_ard=True,
    hyperparameter_maxiter=25,
    hyperparameter_min_observations=None,
    hyperparameter_refit_interval=None,
    verbose=False,
    progress_every=25,
):
    """Run GP inference with entropy reduction, MI-ALK, or A-BMAL acquisition."""
    acquisition_policy = {"ours": "entropy"}.get(acquisition_policy, acquisition_policy)
    if hyperparameter_refit_interval is None:
        hyperparameter_refit_interval = _default_hyperparameter_refit_interval(
            acquisition_policy, cfg, abmal_candidate_batch_size
        )
    if not isinstance(progress_every, (int, np.integer)) or progress_every < 1:
        raise ValueError("progress_every must be a positive integer.")
    if not isinstance(hyperparameter_refit_interval, (int, np.integer)) or hyperparameter_refit_interval < 1:
        raise ValueError("hyperparameter_refit_interval must be a positive integer.")
    progress_seconds = 0.0

    def report(message):
        nonlocal progress_seconds
        if verbose:
            start = time.perf_counter()
            print(f"{run_name} | {message}", flush=True)
            progress_seconds += time.perf_counter() - start

    if seed is None:
        seed = cfg.seed
    rng = np.random.default_rng(seed)
    coords_m = _as_feature_matrix(coords_m, "coords_m")
    if kernel_inputs is None:
        kernel_inputs = coords_m
    kernel_inputs = _as_feature_matrix(kernel_inputs, "kernel_inputs")
    if hyperparameter_min_observations is None:
        hyperparameter_min_observations = max(20, 2 * kernel_inputs.shape[1])
    hyperparameter_min_observations = int(hyperparameter_min_observations)
    if hyperparameter_min_observations < 2:
        raise ValueError("hyperparameter_min_observations must be at least two.")
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    if len(coords_m) != len(y_true) or len(kernel_inputs) != len(y_true):
        raise ValueError(
            "coords_m, kernel_inputs, and y_true must have the same length."
        )
    n = len(y_true)
    if n_classes is None:
        n_classes = int(np.max(y_true)) + 1
    n_classes = int(n_classes)
    if eligible_mask is None:
        eligible_mask = np.ones(n, dtype=bool)
    if eval_mask is None:
        eval_mask = eligible_mask.copy()

    if initial_train_inputs is None:
        initial_train_inputs = np.empty((0, kernel_inputs.shape[1]))
    if initial_train_labels is None:
        initial_train_labels = np.empty(0, dtype=int)

    gp = OrdinalGaussianProcess(
        kernel,
        n_classes=n_classes,
        noise_variance=noise_variance,
    )
    pool_limit = getattr(cfg, "external_acquisition_pool_size", None)
    report(f"initial GP fit: {len(initial_train_labels)} training labels, {n} active buildings; "
           f"MI candidate/reference cap={pool_limit if pool_limit is not None else 'full pool'}"
           if acquisition_policy in {"mi_alk", "abmal"}
           else f"initial GP fit: {len(initial_train_labels)} training labels, {n} active buildings")
    start = time.perf_counter()
    gp.fit(initial_train_inputs, initial_train_labels)
    initial_fit_seconds = time.perf_counter() - start
    report(f"initial GP fit completed in {initial_fit_seconds:.3f}s")
    n_initial_labels = gp.n_observations
    hyperparameter_fit_count = 0
    last_hyperparameter_attempt_observations = -1

    def refit_hyperparameters(force=False):
        nonlocal hyperparameter_fit_count
        nonlocal last_hyperparameter_attempt_observations
        if (
            not optimize_hyperparameters
            or gp.n_observations < hyperparameter_min_observations
            or (
                not force
                and gp.n_observations - last_hyperparameter_attempt_observations
                < hyperparameter_refit_interval
            )
        ):
            return {"optimized": False, "reason": "warmup_or_interval"}
        # Failed attempts also consume an interval; otherwise a failure would
        # trigger another expensive fit at the next acquisition.
        last_hyperparameter_attempt_observations = gp.n_observations
        info = gp.optimize_hyperparameters(
            ard=bool(hyperparameter_ard),
            maxiter=int(hyperparameter_maxiter),
        )
        if info.get("optimized", False):
            hyperparameter_fit_count += 1
        return info

    report("initial hyperparameter optimization starting")
    start = time.perf_counter()
    refit_hyperparameters()
    initial_refit_seconds = time.perf_counter() - start
    report(f"initial hyperparameter optimization completed in {initial_refit_seconds:.3f}s")
    observed = np.zeros(n, dtype=bool)
    report("initial full-field posterior starting")
    start = time.perf_counter()
    posterior_mean, posterior_variance, posterior_projection = gp.posterior(
        kernel_inputs,
        return_projection=True,
    )
    beliefs = ordinal_gaussian_probabilities(
        posterior_mean,
        posterior_variance,
        n_classes,
    )
    initial_posterior_seconds = time.perf_counter() - start
    acquisition_prior = beliefs.copy()
    report(f"initial posterior completed in {initial_posterior_seconds:.3f}s")

    initial_nodes = choose_spread_initial_nodes(
        coords_m,
        eligible_mask,
        cfg.n_agents,
        seed=seed,
    )
    agents = [{
        "id": agent_id,
        "pos": coords_m[node].copy(),
        "route": [],
        "target": None,
        "remaining_time": 0.0,
        "distance_m": 0.0,
    } for agent_id, node in enumerate(initial_nodes)]
    agent_initial = pd.DataFrame([
        {"agent": agent["id"], "x": agent["pos"][0], "y": agent["pos"][1]}
        for agent in agents
    ])

    history = [compute_metrics(
        beliefs,
        y_true,
        observed,
        eval_mask,
        coords_m,
        cfg,
        total_agent_distance(agents),
        0.0,
    )]
    sample_records = []
    leg_records = []
    candidate_records = []
    current_time = 0.0
    stage_seconds = dict(acquisition=0.0, gp_update=0.0, hyperparameter_refit=0.0, posterior=0.0)
    largest_candidate_pool = 0
    largest_reference_pool = 0

    def assign_next_leg(agent_id):
        nonlocal largest_candidate_pool, largest_reference_pool
        agent = agents[agent_id]
        if observed.sum() >= cfg.total_observation_budget:
            agent["target"] = None
            agent["remaining_time"] = np.inf
            return
        while True:
            agent["route"] = [
                node for node in agent["route"]
                if eligible_mask[node] and not observed[node]
            ]
            if not agent["route"]:
                show_progress = observed.sum() == 0
                if show_progress:
                    report(f"acquisition starting after {int(observed.sum())} observations")
                start = time.perf_counter()
                route, candidate_frame = plan_gp_agent_route(
                    agent_id,
                    agents,
                    beliefs,
                    posterior_mean,
                    posterior_variance,
                    posterior_projection,
                    gp,
                    observed,
                    eval_mask,
                    eligible_mask,
                    graph,
                    coords_m,
                    kernel_inputs,
                    cfg,
                    acquisition_policy=acquisition_policy,
                    mi_epsilon=mi_epsilon,
                    mi_max_neighbors=mi_max_neighbors,
                    abmal_candidate_batch_size=abmal_candidate_batch_size,
                    rng=rng,
                    acquisition_prior=acquisition_prior,
                )
                acquisition_seconds = time.perf_counter() - start
                stage_seconds["acquisition"] += acquisition_seconds
                pool_counts = ""
                if len(candidate_frame) and "n_candidates" in candidate_frame:
                    n_candidates = int(candidate_frame["n_candidates"].iloc[0])
                    largest_candidate_pool = max(largest_candidate_pool, n_candidates)
                    pool_counts = f"; candidates={n_candidates}"
                    if acquisition_policy in {"mi_alk", "abmal"}:
                        n_reference = int(candidate_frame["mi_reference_size"].iloc[0])
                        largest_reference_pool = max(largest_reference_pool, n_reference)
                        pool_counts += f"; unknown reference={n_reference}"
                if show_progress:
                    report(f"acquisition completed in {acquisition_seconds:.3f}s{pool_counts}")
                agent["route"] = route
                if len(candidate_frame):
                    candidate_frame = candidate_frame.copy()
                    candidate_frame["agent"] = agent_id
                    candidate_frame["time"] = current_time
                    candidate_records.append(candidate_frame)
            if not agent["route"]:
                agent["target"] = None
                agent["remaining_time"] = np.inf
                return

            target = int(agent["route"].pop(0))
            if observed[target] or not eligible_mask[target]:
                continue
            start = agent["pos"].copy()
            end = coords_m[target].copy()
            distance = float(np.linalg.norm(end - start))
            travel_time = distance / max(cfg.agent_speed_m_per_step, 1e-12)
            agent["target"] = target
            agent["remaining_time"] = travel_time
            leg_records.append({
                "agent": agent_id,
                "from_x": start[0],
                "from_y": start[1],
                "to_x": end[0],
                "to_y": end[1],
                "target": target,
                "start_time": current_time,
                "end_time": current_time + travel_time,
                "distance_m": distance,
            })
            return

    setup_progress_seconds = progress_seconds
    online_start = time.perf_counter()
    for agent_id in range(cfg.n_agents):
        assign_next_leg(agent_id)

    while (
        observed.sum() < cfg.total_observation_budget
        and (eligible_mask & ~observed).any()
    ):
        remaining = np.array(
            [agent["remaining_time"] for agent in agents],
            dtype=float,
        )
        if not np.isfinite(remaining).any():
            break
        arriving_agent = int(np.nanargmin(remaining))
        elapsed = float(remaining[arriving_agent])
        current_time += elapsed
        advance_agents(agents, coords_m, elapsed)

        agent = agents[arriving_agent]
        target = agent["target"]
        if target is None:
            assign_next_leg(arriving_agent)
            continue

        distance = float(np.linalg.norm(coords_m[target] - agent["pos"]))
        agent["distance_m"] += distance
        agent["pos"] = coords_m[target].copy()

        if not observed[target] and eligible_mask[target]:
            before = beliefs.copy()
            observed[target] = True
            observation_count = int(observed.sum())
            show_progress = observation_count == 1 or observation_count % progress_every == 0 or observation_count >= cfg.total_observation_budget
            previous_mean = posterior_mean
            previous_variance = posterior_variance
            previous_projection = posterior_projection
            start = time.perf_counter()
            gp.add_observation(kernel_inputs[target], y_true[target])
            update_seconds = time.perf_counter() - start
            stage_seconds["gp_update"] += update_seconds
            route_complete = len(agent["route"]) == 0
            should_refit = (
                acquisition_policy == "mi_alk"
                or route_complete
                or observed.sum() >= cfg.total_observation_budget
            )
            if observation_count == 1 and should_refit:
                report(f"obs {observation_count}/{cfg.total_observation_budget}: "
                       f"hyperparameter refit starting with {gp.n_observations} training labels")
            start = time.perf_counter()
            hyperparameter_info = (
                refit_hyperparameters(
                    force=observation_count >= cfg.total_observation_budget
                )
                if should_refit
                else {"optimized": False, "reason": "batch_in_progress"}
            )
            refit_seconds = time.perf_counter() - start
            stage_seconds["hyperparameter_refit"] += refit_seconds
            if observation_count == 1:
                report(f"obs {observation_count}: refit={refit_seconds:.3f}s; posterior update starting")
            start = time.perf_counter()
            if hyperparameter_info.get("optimized", False):
                posterior_mean, posterior_variance, posterior_projection = gp.posterior(
                    kernel_inputs,
                    return_projection=True,
                )
            else:
                posterior_mean, posterior_variance, posterior_projection = (
                    _rank_one_posterior_update(
                        gp,
                        kernel_inputs,
                        target,
                        y_true[target],
                        previous_mean,
                        previous_variance,
                        previous_projection,
                    )
                )
            beliefs = ordinal_gaussian_probabilities(
                posterior_mean,
                posterior_variance,
                n_classes,
            )
            beliefs[observed] = one_hot(y_true[observed], n_classes)
            posterior_seconds = time.perf_counter() - start
            stage_seconds["posterior"] += posterior_seconds
            if show_progress:
                report(f"obs {observation_count}/{cfg.total_observation_budget}, labels={gp.n_observations}: "
                       f"cumulative acquisition={stage_seconds['acquisition']:.2f}s, "
                       f"refits={stage_seconds['hyperparameter_refit']:.2f}s, "
                       f"posterior={stage_seconds['posterior']:.2f}s")
            local_nodes = graph_hop_nodes(
                graph["neighbors"],
                int(target),
                cfg.local_hops,
            )
            local_unobserved = local_nodes[~observed[local_nodes]]
            global_unobserved = ~observed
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
                "gp_observations": gp.n_observations,
                "initial_gp_observations": n_initial_labels,
                "sequential_gp_observations": (
                    gp.n_observations - n_initial_labels
                ),
                "hyperparameter_refit": bool(
                    hyperparameter_info.get("optimized", False)
                ),
                "hyperparameter_fit_count": hyperparameter_fit_count,
                "hyperparameter_converged": hyperparameter_info.get("success"),
                "hyperparameter_iterations": hyperparameter_info.get("iterations", 0),
                "gp_update_seconds": update_seconds,
                "hyperparameter_refit_seconds": refit_seconds,
                "posterior_seconds": posterior_seconds,
                "gp_kernel_family": type(gp.kernel).__name__,
                "gp_rq_alpha": getattr(gp.kernel, "alpha", None),
                "gp_signal_variance": float(gp.kernel.signal_variance),
                "gp_noise_variance": float(gp.noise_variance),
                "gp_length_scale": str(gp.kernel.length_scale),
                "mean_l1_belief_change_unobserved": (
                    float(np.abs(beliefs[global_unobserved] - before[global_unobserved]).sum(axis=1).mean())
                    if global_unobserved.any() else np.nan
                ),
                "mean_l1_belief_change_local": (
                    float(np.abs(beliefs[local_unobserved] - before[local_unobserved]).sum(axis=1).mean())
                    if len(local_unobserved) else np.nan
                ),
            })
            history.append(compute_metrics(
                beliefs,
                y_true,
                observed,
                eval_mask,
                coords_m,
                cfg,
                total_agent_distance(agents),
                current_time,
            ))

        agent["target"] = None
        agent["remaining_time"] = 0.0
        assign_next_leg(arriving_agent)

    if history:
        history[-1]["total_distance_m"] = total_agent_distance(agents)
        history[-1]["distance_per_observation_m"] = (
            total_agent_distance(agents) / max(int(observed.sum()), 1)
        )

    online_elapsed_seconds = time.perf_counter() - online_start - (progress_seconds - setup_progress_seconds)
    history_frame = pd.DataFrame(history)
    history_frame.attrs["online_elapsed_seconds"] = online_elapsed_seconds
    history_frame.attrs["stage_timings"] = {
        **{f"online_{stage}_seconds": value for stage, value in stage_seconds.items()},
        "initial_gp_fit_seconds": initial_fit_seconds,
        "initial_hyperparameter_refit_seconds": initial_refit_seconds,
        "initial_posterior_seconds": initial_posterior_seconds,
        "largest_candidate_pool": largest_candidate_pool,
        "largest_mi_reference_pool": largest_reference_pool if acquisition_policy != "entropy" else np.nan,
    }

    return (
        beliefs,
        observed,
        history_frame,
        pd.DataFrame(sample_records),
        pd.DataFrame(leg_records),
        pd.concat(candidate_records, ignore_index=True)
        if candidate_records else pd.DataFrame(),
        agent_initial,
    )


def run_gp_experiment_suite(
    coords_m,
    y_true,
    graph,
    cfg,
    kernel,
    kernel_inputs=None,
    noise_variance=0.25,
    n_runs=30,
    experiment_name="gp_entropy_3a",
    initial_training_masks=None,
    acquisition_policy="entropy",
    mi_epsilon=0.90,
    mi_max_neighbors=250,
    abmal_candidate_batch_size=30,
    optimize_hyperparameters=True,
    hyperparameter_ard=True,
    hyperparameter_maxiter=25,
    hyperparameter_min_observations=None,
    hyperparameter_refit_interval=None,
    verbose=False,
    progress_every=25,
    detailed_progress=False,
    checkpoint_dir=None,
    resume=True,
    legacy_csvs=None,
):
    coords_m = _as_feature_matrix(coords_m, "coords_m")
    if kernel_inputs is None:
        kernel_inputs = coords_m
    kernel_inputs = _as_feature_matrix(kernel_inputs, "kernel_inputs")
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    if len(coords_m) != len(y_true) or len(kernel_inputs) != len(y_true):
        raise ValueError(
            "coords_m, kernel_inputs, and y_true must have the same length."
        )
    if hyperparameter_min_observations is None:
        hyperparameter_min_observations = max(20, 2 * kernel_inputs.shape[1])
    hyperparameter_min_observations = int(hyperparameter_min_observations)
    acquisition_policy = {"ours": "entropy"}.get(acquisition_policy, acquisition_policy)
    if acquisition_policy not in {"entropy", "mi_alk", "abmal"}:
        raise ValueError(
            "acquisition_policy must be 'entropy', 'mi_alk', or 'abmal'."
        )

    cfg_run = (
        replace(cfg, route_batch_size=1)
        if acquisition_policy == "mi_alk"
        else cfg
    )
    if hyperparameter_refit_interval is None:
        hyperparameter_refit_interval = _default_hyperparameter_refit_interval(
            acquisition_policy, cfg_run, abmal_candidate_batch_size
        )
    hyperparameter_refit_interval = int(hyperparameter_refit_interval)
    if hyperparameter_refit_interval < 1:
        raise ValueError("hyperparameter_refit_interval must be positive.")

    n_runs = int(n_runs)
    pool_size = (
        getattr(cfg, "external_acquisition_pool_size", None)
        if acquisition_policy in {"mi_alk", "abmal"} else None
    )
    pool_metadata = {
        "external_acquisition_pool_size": pool_size,
        "mi_reference_scope": (
            "not_applicable" if acquisition_policy == "entropy"
            else "sampled_pool" if pool_size is not None else "full_unobserved_pool"
        ),
    }
    if acquisition_policy == "entropy":
        pool_metadata["acquisition_expectation"] = cfg_run.acquisition_expectation
    if initial_training_masks is None:
        initial_training_masks = [
            np.zeros(len(y_true), dtype=bool) for _ in range(n_runs)
        ]
    if len(initial_training_masks) != n_runs:
        raise ValueError("Provide one initial training mask per run.")

    checkpoints = TrialCheckpoints(
        checkpoint_dir, experiment_name,
        dict(cfg=cfg_run, kernel=kernel, coords=coords_m, features=kernel_inputs,
             labels=y_true, graph=graph, noise_variance=noise_variance,
             acquisition=acquisition_policy, mi_epsilon=mi_epsilon,
             mi_max_neighbors=mi_max_neighbors, batch_size=abmal_candidate_batch_size,
             optimize=optimize_hyperparameters, ard=hyperparameter_ard,
             maxiter=hyperparameter_maxiter,
             hyperparameter_min_observations=hyperparameter_min_observations,
             hyperparameter_refit_interval=hyperparameter_refit_interval),
        source_files=("gaussian_process.py", "calfire_data.py", "inference.py", "metrics.py",
                      "routing.py", "acquisition.py", "simulation.py", "checkpoints.py"),
    )

    histories = []
    summaries = []
    n_classes = int(np.max(y_true)) + 1
    for run_id, initial_mask in enumerate(initial_training_masks):
        initial_mask = np.asarray(initial_mask, dtype=bool)
        if initial_mask.shape != (len(y_true),):
            raise ValueError("Each initial training mask must match y_true.")
        active_mask = ~initial_mask
        if active_mask.sum() < cfg_run.n_agents:
            raise ValueError("The active field has fewer nodes than agents.")
        seed = cfg_run.seed + 5000 * run_id
        identity = dict(seed=seed, initial_mask=initial_mask)
        cached = checkpoints.load(run_id, identity) if resume else None
        status = "cached"
        if cached is None and resume and legacy_csvs is not None:
            cached = import_legacy_gp_trial(
                legacy_csvs, experiment_name, run_id,
                dict(simulation_seed=seed, n_initial_labels=int(initial_mask.sum()),
                     n_active_nodes=int(active_mask.sum()), n_agents=cfg_run.n_agents,
                     acquisition=acquisition_policy, signal_variance=kernel.signal_variance,
                     kernel_family=type(kernel).__name__, rq_alpha=getattr(kernel, "alpha", None),
                     length_scale=str(kernel.length_scale), noise_variance=noise_variance,
                     optimize_hyperparameters=bool(optimize_hyperparameters),
                     hyperparameter_ard=bool(hyperparameter_ard),
                     hyperparameter_maxiter=int(hyperparameter_maxiter),
                     hyperparameter_min_observations=hyperparameter_min_observations,
                     hyperparameter_refit_interval=hyperparameter_refit_interval,
                     mi_epsilon=mi_epsilon, mi_max_neighbors=mi_max_neighbors,
                     abmal_candidate_batch_size=abmal_candidate_batch_size, **pool_metadata),
                min(cfg_run.total_observation_budget, int(active_mask.sum())),
            )
            if cached is not None:
                checkpoints.save(run_id, identity, *cached)
                status = "imported"
        if cached is not None:
            cached_history, cached_summary = cached
            histories.append(cached_history)
            summaries.append(cached_summary)
            if verbose:
                print(f"{experiment_name} | {run_id + 1}/{n_runs} {status} | "
                      f"accuracy={cached_summary['final_acc']:.3f}", flush=True)
            continue

        coords_active = coords_m[active_mask]
        inputs_active = kernel_inputs[active_mask]
        y_active = y_true[active_mask]
        run_graph = (
            graph
            if not initial_mask.any()
            else build_radius_neighbor_graph(coords_active, cfg_run.radius_m)
        )
        result = run_gp_sampling_simulation(
            coords_active,
            y_active,
            run_graph,
            cfg_run,
            kernel,
            kernel_inputs=inputs_active,
            noise_variance=noise_variance,
            initial_train_inputs=kernel_inputs[initial_mask],
            initial_train_labels=y_true[initial_mask],
            n_classes=n_classes,
            seed=seed,
            run_name=f"{experiment_name}_run{run_id}",
            acquisition_policy=acquisition_policy,
            mi_epsilon=mi_epsilon,
            mi_max_neighbors=mi_max_neighbors,
            abmal_candidate_batch_size=abmal_candidate_batch_size,
            optimize_hyperparameters=optimize_hyperparameters,
            hyperparameter_ard=hyperparameter_ard,
            hyperparameter_maxiter=hyperparameter_maxiter,
            hyperparameter_min_observations=hyperparameter_min_observations,
            hyperparameter_refit_interval=hyperparameter_refit_interval,
            verbose=detailed_progress,
            progress_every=progress_every,
        )
        _, _, history, sample_log, _, _, _ = result
        online_elapsed_seconds = history.attrs["online_elapsed_seconds"]
        stage_timings = history.attrs["stage_timings"]
        n_initial_labels = int(initial_mask.sum())
        prior_name = (
            "gaussian_process_20pct"
            if n_initial_labels
            else "gaussian_process_zero"
        )
        history = history.assign(
            experiment=experiment_name,
            run_id=run_id,
            prior=prior_name,
            acquisition=acquisition_policy,
            n_agents=cfg_run.n_agents,
            simulation_seed=seed,
            n_initial_labels=n_initial_labels,
            n_active_nodes=int(active_mask.sum()),
            **pool_metadata,
        )
        histories.append(history)
        summary = summarize_history(history, experiment_name).iloc[0].to_dict()
        summary.update({
            **pool_metadata,
            **stage_timings,
            "experiment": experiment_name,
            "run_id": run_id,
            "prior": prior_name,
            "acquisition": acquisition_policy,
            "n_agents": cfg_run.n_agents,
            "simulation_seed": seed,
            "n_initial_labels": n_initial_labels,
            "n_active_nodes": int(active_mask.sum()),
            "kernel_family": type(kernel).__name__,
            "rq_alpha": getattr(kernel, "alpha", None),
            "final_rq_alpha": (sample_log["gp_rq_alpha"].iloc[-1]
                               if len(sample_log) else getattr(kernel, "alpha", None)),
            "signal_variance": kernel.signal_variance,
            "length_scale": str(kernel.length_scale),
            "noise_variance": float(noise_variance),
            "optimize_hyperparameters": bool(optimize_hyperparameters),
            "hyperparameter_ard": bool(hyperparameter_ard),
            "hyperparameter_maxiter": int(hyperparameter_maxiter),
            "hyperparameter_min_observations": hyperparameter_min_observations,
            "hyperparameter_refit_interval": hyperparameter_refit_interval,
            "final_signal_variance": (
                float(sample_log["gp_signal_variance"].iloc[-1])
                if len(sample_log) else float(kernel.signal_variance)
            ),
            "final_noise_variance": (
                float(sample_log["gp_noise_variance"].iloc[-1])
                if len(sample_log) else float(noise_variance)
            ),
            "final_length_scale": (
                str(sample_log["gp_length_scale"].iloc[-1])
                if len(sample_log) else str(kernel.length_scale)
            ),
            "hyperparameter_fit_count": (
                int(sample_log["hyperparameter_fit_count"].iloc[-1])
                if len(sample_log) else 0
            ),
            "nonconverged_online_refits": int((sample_log["hyperparameter_refit"]
                & sample_log["hyperparameter_converged"].eq(False)).sum()) if len(sample_log) else 0,
            "mi_epsilon": float(mi_epsilon),
            "mi_max_neighbors": int(mi_max_neighbors),
            "abmal_candidate_batch_size": int(abmal_candidate_batch_size),
            "online_compute_seconds": online_elapsed_seconds,
            "milliseconds_per_observation": (
                1000.0 * online_elapsed_seconds / max(summary["obs"], 1)
            ),
        })
        checkpoints.save(run_id, identity, history, summary)
        summaries.append(summary)
        if verbose:
            print(
                f"{experiment_name} | {run_id + 1}/{n_runs} "
                f"{'saved' if checkpoint_dir is not None else 'done'} | "
                f"accuracy={summary['final_acc']:.3f}", flush=True,
            )

    history = pd.concat(histories, ignore_index=True)
    raw = pd.DataFrame(summaries)
    summary = pd.DataFrame([{
        **pool_metadata,
        "experiment": experiment_name,
        "n_runs": raw["run_id"].nunique(),
        "n_trials": len(raw),
        "final_acc_mean": raw["final_acc"].mean(),
        "final_acc_std": raw["final_acc"].std(),
        "final_bal_acc_mean": raw["final_bal_acc"].mean(),
        "final_quadratic_weighted_kappa_mean": raw["final_quadratic_weighted_kappa"].mean(),
        "final_ordinal_mae_mean": raw["final_ordinal_mae"].mean(),
        "final_expected_mae_mean": raw["final_expected_mae"].mean(),
        "distance_per_obs_m_mean": raw["distance_per_obs_m"].mean(),
        "milliseconds_per_observation_mean": raw[
            "milliseconds_per_observation"
        ].mean(),
        "milliseconds_per_observation_std": raw[
            "milliseconds_per_observation"
        ].std(),
        "n_initial_labels_mean": raw["n_initial_labels"].mean(),
        "n_active_nodes_mean": raw["n_active_nodes"].mean(),
        "kernel_family": type(kernel).__name__,
        "rq_alpha": getattr(kernel, "alpha", None),
        "signal_variance": float(kernel.signal_variance),
        "length_scale": str(kernel.length_scale),
        "noise_variance": float(noise_variance),
        "optimize_hyperparameters": bool(optimize_hyperparameters),
        "hyperparameter_ard": bool(hyperparameter_ard),
        "hyperparameter_maxiter": int(hyperparameter_maxiter),
        "hyperparameter_min_observations": hyperparameter_min_observations,
        "hyperparameter_refit_interval": hyperparameter_refit_interval,
        "final_signal_variance_mean": raw["final_signal_variance"].mean(),
        "final_noise_variance_mean": raw["final_noise_variance"].mean(),
        "hyperparameter_fit_count_mean": raw[
            "hyperparameter_fit_count"
        ].mean(),
        "acquisition": acquisition_policy,
        "mi_epsilon": float(mi_epsilon),
        "mi_max_neighbors": int(mi_max_neighbors),
        "abmal_candidate_batch_size": int(abmal_candidate_batch_size),
    }])
    return history, raw, summary
