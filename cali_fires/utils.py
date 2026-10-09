import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error

from metrics import ordinal_hard_metrics

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    def root_mean_squared_error(y_true, y_pred):
        return np.sqrt(mean_squared_error(y_true, y_pred))

class DamageMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims=(64, 32), dropout=0.1):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def make_stratified_train_mask(y, train_frac, seed):
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    train_idx, _ = next(splitter.split(np.zeros((len(y), 1)), y))
    mask = np.zeros(len(y), dtype=bool)
    mask[train_idx] = True
    return mask


def fit_preprocessor(X, train_mask):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X[train_mask])
    scaler.fit(X_train_imp)
    return imputer, scaler


def transform_features(X, imputer, scaler):
    return scaler.transform(imputer.transform(X)).astype(np.float32)


def train_damage_mlp(X, y, train_mask, cfg, seed=0, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)

    imputer, scaler = fit_preprocessor(X, train_mask)
    X_scaled = transform_features(X, imputer, scaler)

    X_train = torch.tensor(X_scaled[train_mask], dtype=torch.float32)
    y_train = torch.tensor(y[train_mask], dtype=torch.long)

    model = DamageMLP(
        input_dim=X_scaled.shape[1],
        num_classes=int(y.max()) + 1,
        hidden_dims=cfg.dnn_hidden_dims,
        dropout=cfg.dnn_dropout,
    )

    drop_last = (len(X_train) % cfg.dnn_batch_size == 1)
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=cfg.dnn_batch_size,
        shuffle=True,
        drop_last=drop_last,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.dnn_lr, weight_decay=cfg.dnn_weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(cfg.dnn_epochs):
        total_loss = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
        if verbose and (epoch + 1) % 50 == 0:
            print(f"epoch={epoch + 1}, train_loss={total_loss / len(X_train):.4f}")

    return model, imputer, scaler


def predict_damage_mlp(model, X, imputer, scaler):
    X_scaled = transform_features(X, imputer, scaler)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_scaled, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return probs


def evaluate_prob_predictions(probs, y, eval_mask, observed_mask=None):
    """Evaluate probabilities on eligible, unobserved nodes."""
    eval_mask = np.asarray(eval_mask, dtype=bool)
    if observed_mask is None:
        observed_mask = np.zeros_like(eval_mask, dtype=bool)
    else:
        observed_mask = np.asarray(observed_mask, dtype=bool)

    score_mask = eval_mask & (~observed_mask)
    assert not np.any(score_mask & observed_mask), "DNN score_mask includes observed/training nodes."
    if score_mask.sum() == 0:
        return {
            "n_eval_unobserved": 0,
            "n_observed_excluded": int((eval_mask & observed_mask).sum()),
            "unobserved_accuracy": np.nan,
            "unobserved_balanced_accuracy": np.nan,
            "ordinal_mae": np.nan,
            "severe_miss_rate": np.nan,
            "quadratic_weighted_kappa": np.nan,
            "expected_mae": np.nan,
            "expected_rmse": np.nan,
            "mean_expected_damage": np.nan,
            "mean_true_damage": np.nan,
        }

    pred = probs.argmax(axis=1)
    expected_damage = probs @ np.arange(probs.shape[1])
    y_eval = y[score_mask]
    pred_eval = pred[score_mask]
    acc = accuracy_score(y_eval, pred_eval)
    bal_acc = balanced_accuracy_score(y_eval, pred_eval)

    return {
        "n_eval_unobserved": int(score_mask.sum()),
        "n_observed_excluded": int((eval_mask & observed_mask).sum()),
        "unobserved_accuracy": acc,
        "unobserved_balanced_accuracy": bal_acc,
        **ordinal_hard_metrics(y_eval, pred_eval),
        "expected_mae": mean_absolute_error(y_eval, expected_damage[score_mask]),
        "expected_rmse": root_mean_squared_error(y_eval, expected_damage[score_mask]),
        "mean_expected_damage": float(expected_damage[score_mask].mean()),
        "mean_true_damage": float(y_eval.mean()),
    }

def build_radius_graph(coords_m, radius_m):
    tree = cKDTree(coords_m)
    pairs = np.array(list(tree.query_pairs(radius_m)), dtype=int)

    neighbors = [[] for _ in range(len(coords_m))]
    neighbor_weights = [[] for _ in range(len(coords_m))]
    if len(pairs) == 0:
        edge_i = np.array([], dtype=int)
        edge_j = np.array([], dtype=int)
    else:
        edge_i = pairs[:, 0]
        edge_j = pairs[:, 1]
        for i, j in pairs:
            neighbors[i].append(int(j))
            neighbors[j].append(int(i))
            neighbor_weights[i].append(1.0)
            neighbor_weights[j].append(1.0)

    return {"neighbors": neighbors, "neighbor_weights": neighbor_weights, "edge_i": edge_i, "edge_j": edge_j}


def connected_component_sizes(graph):
    neighbors = graph["neighbors"]
    seen = np.zeros(len(neighbors), dtype=bool)
    sizes = []
    for start in range(len(neighbors)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in neighbors[node]:
                if not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)
        sizes.append(size)
    return np.asarray(sizes, dtype=int)


def make_pairwise_psi(K):
    """Potts penalty: zero for equal labels and one otherwise."""
    psi = np.ones((K, K), dtype=float)
    np.fill_diagonal(psi, 0.0)
    return psi
