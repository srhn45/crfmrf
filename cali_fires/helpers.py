import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator


PAPER_STYLE = {
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "figure.titlesize": 13,
    "lines.linewidth": 1.8,
    "lines.markersize": 5.5,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}

LINE_STYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D")

plt.rcParams.update(PAPER_STYLE)

try:
    from IPython.display import display
except ImportError:
    display = print

def print_compact_table(df, title=None, max_rows=20, max_cols=12, precision=4):
    if title:
        print("\n" + title)
        print("-" * len(title))

    view = df.copy()
    if len(view) > max_rows:
        view = view.head(max_rows)
    if view.shape[1] > max_cols:
        view = view.iloc[:, :max_cols]

    with pd.option_context(
        "display.width", 160,
        "display.max_columns", max_cols,
        "display.max_rows", max_rows,
        "display.precision", precision,
    ):
        display(view)


def method_label(record):
    model = {
        "uniform": "MRF",
        "dnn20": "DNN-CRF",
        "adaptive": "Adaptive-unary CRF",
    }[record["prior"]]
    policy = {
        "entropy_change": "entropy reduction",
        "random": "random",
        "abmal": "A-BMAL",
    }[record["acquisition"]]
    n_agents = int(record["n_agents"])
    agents = "1 agent" if n_agents == 1 else f"{n_agents} agents"
    return f"{model}, {policy} ({agents})"

def lonlat_to_local_meters(lon, lat):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lon0 = np.nanmean(lon)
    lat0 = np.nanmean(lat)
    x = (lon - lon0) * 111_320.0 * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * 110_540.0
    return np.column_stack([x, y])

def load_damage_data(building_path, site_path):
    """Join site predictors to building rows without duplicating or reordering them."""
    buildings = pd.read_csv(building_path)
    site = pd.read_csv(site_path)
    for name, frame, required in (
        ("building", buildings, {"SiteID", "Longitude", "Latitude", "ATC_Tag"}),
        ("site", site, {"SiteID"}),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing {name} columns: {sorted(missing)}")
        if frame["SiteID"].isna().any():
            raise ValueError(f"The {name} file contains missing SiteID values.")
    if site["SiteID"].duplicated().any():
        raise ValueError("SiteID must be unique in the site file; duplicate sites would duplicate buildings.")
    if not buildings["SiteID"].isin(site["SiteID"]).all():
        raise ValueError("Some buildings have no matching SiteID in the site file.")

    # Labels and locations belong to the building file, never to the predictors.
    site = site.drop(columns=["ATC_Tag", "Longitude", "Latitude"], errors="ignore")
    overlap = set(buildings.columns).intersection(site.columns) - {"SiteID"}
    df = buildings.merge(
        site, on="SiteID", how="left", sort=False, validate="many_to_one",
        suffixes=("_building", "_site"),
    )
    df = df.dropna(subset=["Longitude", "Latitude", "ATC_Tag"]).reset_index(drop=True)

    class_names = ["Green", "Yellow", "Red"]
    label_to_id = {name: i for i, name in enumerate(class_names)}
    df = df[df["ATC_Tag"].isin(label_to_id)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No buildings have a valid location and damage label.")
    if not np.isfinite(df[["Longitude", "Latitude"]].to_numpy(dtype=float)).all():
        raise ValueError("Building coordinates must be finite.")

    y_true = df["ATC_Tag"].map(label_to_id).to_numpy(dtype=int)
    coords_m = lonlat_to_local_meters(df["Longitude"], df["Latitude"])

    excluded = {
        "ATC_Tag", "SiteID", "Longitude", "Latitude",
        "Unnamed: 0", "Unnamed: 0_building", "Unnamed: 0_site",
    }
    feature_cols = [
        c for c in df.columns
        if c not in excluded and not c.startswith("Unnamed:")
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not feature_cols:
        raise ValueError("No numeric building/site predictors were found.")
    X_features = df[feature_cols].to_numpy(dtype=float)
    if np.isinf(X_features).any():
        raise ValueError("Building/site predictors contain infinity; correct these values before fitting.")
    sources = {
        (f"{column}_{origin}" if column in overlap else column): origin
        for origin, frame in (("building", buildings), ("site", site))
        for column in frame.columns if column != "SiteID"
    }
    df.attrs["feature_sources"] = sources

    return df, y_true, coords_m, X_features, feature_cols, class_names


def gp_feature_audit(df, feature_cols, gp_inputs, coords_m=None):
    """Check feature identity/order and describe the actual GP inputs."""
    from gaussian_process import prepare_gp_features

    raw = df.loc[:, feature_cols].to_numpy(dtype=float)
    feature_cols = list(feature_cols)
    if coords_m is not None:
        coords_m = np.asarray(coords_m, dtype=float)
        if coords_m.shape != (len(raw), 2) or not np.isfinite(coords_m).all():
            raise ValueError("Coordinates must contain two finite columns aligned with building rows.")
        raw = np.column_stack([raw, coords_m])
        feature_cols += ["Local easting (m)", "Local northing (m)"]
    expected = prepare_gp_features(raw)
    if np.shape(gp_inputs) != raw.shape or not np.allclose(gp_inputs, expected):
        raise ValueError("GP inputs do not match the named building/site features in row order.")
    sources = dict(df.attrs.get("feature_sources", {}))
    sources.update({"Local easting (m)": "spatial", "Local northing (m)": "spatial"})
    return pd.DataFrame({
        "Feature": feature_cols,
        "Source": [sources.get(column, "unspecified") for column in feature_cols],
        "Missing values imputed": np.isnan(raw).sum(axis=0),
        "Median": np.nanmedian(raw, axis=0),
        "GP mean": np.mean(gp_inputs, axis=0),
        "GP std. dev.": np.std(gp_inputs, axis=0),
    })


def load_antakya_data(data_path):
    """Load the complete Antakya field without dataset subsampling."""
    df = pd.read_csv(data_path)
    required = {"damage_lev", "lon", "lat"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("The Antakya field is empty.")
    values = df.loc[:, sorted(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Antakya labels and coordinates must be finite; no rows are discarded.")
    if not df["damage_lev"].isin([1, 2, 3, 4]).all():
        raise ValueError("Antakya damage levels must be integers from 1 to 4.")
    if not (df["lon"].between(-180, 180).all() and df["lat"].between(-90, 90).all()):
        raise ValueError("Antakya longitude or latitude is outside its valid range.")
    df = df.reset_index(drop=True)
    class_values = np.array([1, 2, 3, 4])
    class_to_id = {value: index for index, value in enumerate(class_values)}
    y_true = df["damage_lev"].map(class_to_id).to_numpy(dtype=int)
    coords_m = lonlat_to_local_meters(df["lon"], df["lat"])

    class_names = [
        f"{value:g}" if isinstance(value, (int, float, np.integer, np.floating))
        else str(value)
        for value in class_values
    ]
    return df, y_true, coords_m, class_names

def save_and_show(fig, output_dir, filename, dpi=300):
    path = output_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to: {path}")
    plt.show()
    plt.close(fig)


def plot_barh(
    df,
    label_col,
    value_col,
    title,
    xlabel,
    output_dir,
    filename,
    xerr_col=None,
    value_fmt="{:.3f}",
):
    """Draw a compact grayscale horizontal comparison."""
    plot_df = df.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(
        figsize=(7.4, max(3.5, 0.48 * len(plot_df) + 1.2)),
        constrained_layout=True,
    )
    xerr = None if xerr_col is None else plot_df[xerr_col].fillna(0.0).to_numpy()
    bars = ax.barh(
        plot_df[label_col],
        plot_df[value_col],
        xerr=xerr,
        color="0.72",
        edgecolor="black",
        linewidth=0.9,
        error_kw={"elinewidth": 1.0, "capthick": 1.0},
        capsize=3 if xerr is not None else 0,
    )

    if len(plot_df) <= 3:
        values = plot_df[value_col].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        offset = 0.012 * max(np.max(np.abs(finite)), 1.0) if len(finite) else 0.01
        for index, (bar, value) in enumerate(zip(bars, values)):
            if np.isfinite(value):
                error = 0.0 if xerr is None else float(xerr[index])
                ax.text(
                    value + error + offset,
                    bar.get_y() + bar.get_height() / 2,
                    value_fmt.format(value),
                    va="center",
                    fontsize=10.5,
                )

    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color="0.82", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0.10)
    save_and_show(fig, output_dir, filename)


def round_numeric_table(df):
    out = df.copy()
    for column in out.columns:
        if column == "Runs":
            out[column] = out[column].astype(int)
        elif column == "Distance per observation (m)":
            out[column] = out[column].round(1)
        elif pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].round(4)
    return out


def build_comparison_tables(active_summary, dnn_summary=None):
    active = active_summary.copy()
    active["Method"] = active.apply(method_label, axis=1)
    active["Training labels"] = np.select(
        [active["prior"].eq("dnn20"), active["prior"].eq("adaptive")],
        ["20%", "Online only"],
        default="None",
    )
    active_common = pd.DataFrame({
        "Method": active["Method"],
        "Training labels": active["Training labels"],
        "Runs": active["n_trials"],
        "Held-out accuracy": active["final_acc_mean"],
        "Std. dev.": active["final_acc_std"],
        "Balanced accuracy": active["final_bal_acc_mean"],
        "Quadratic weighted kappa": active["final_quadratic_weighted_kappa_mean"],
        "Ordinal MAE": active["final_ordinal_mae_mean"],
        "Expected damage MAE": active["final_expected_mae_mean"],
        "Distance per observation (m)": active["distance_per_obs_m_mean"],
    })

    if dnn_summary is None or len(dnn_summary) == 0:
        dnn_common = pd.DataFrame(columns=active_common.columns)
    else:
        dnn = dnn_summary.copy()
        dnn["Method"] = dnn["train_frac"].map(
            lambda value: f"Pretrained DNN ({int(round(100 * value))}% labels)"
        )
        dnn_common = pd.DataFrame({
            "Method": dnn["Method"],
            "Training labels": dnn["train_frac"].map(
                lambda value: f"{int(round(100 * value))}%"
            ),
            "Runs": dnn["n_trials"],
            "Held-out accuracy": dnn["unobserved_accuracy_mean"],
            "Std. dev.": dnn["unobserved_accuracy_std"],
            "Balanced accuracy": dnn["unobserved_balanced_accuracy_mean"],
            "Quadratic weighted kappa": dnn["quadratic_weighted_kappa_mean"],
            "Ordinal MAE": dnn["ordinal_mae_mean"],
            "Expected damage MAE": dnn["expected_mae_mean"],
            "Distance per observation (m)": np.nan,
        })

    combined = (
        active_common.reset_index(drop=True)
        if dnn_common.empty
        else pd.concat([active_common, dnn_common], ignore_index=True)
    )
    accuracy = round_numeric_table(
        combined[[
            "Method",
            "Training labels",
            "Runs",
            "Held-out accuracy",
            "Std. dev.",
            "Balanced accuracy",
            "Ordinal MAE",
            "Expected damage MAE",
        ]].sort_values("Held-out accuracy", ascending=False).reset_index(drop=True)
    )
    kappa = round_numeric_table(
        combined[[
            "Method",
            "Training labels",
            "Runs",
            "Quadratic weighted kappa",
            "Held-out accuracy",
            "Ordinal MAE",
        ]].sort_values("Quadratic weighted kappa", ascending=False).reset_index(drop=True)
    )
    distance = round_numeric_table(
        active_common[[
            "Method",
            "Runs",
            "Distance per observation (m)",
            "Held-out accuracy",
            "Quadratic weighted kappa",
        ]].sort_values("Distance per observation (m)").reset_index(drop=True)
    )
    return accuracy, kappa, distance, combined


def plot_main_comparisons(accuracy, kappa, distance, history, summary, output_dir):
    plot_barh(
        accuracy,
        "Method",
        "Held-out accuracy",
        "Held-out accuracy by method",
        "Held-out accuracy",
        output_dir,
        "figure_accuracy_comparison.png",
        xerr_col="Std. dev.",
    )
    plot_barh(
        kappa,
        "Method",
        "Quadratic weighted kappa",
        "Quadratic weighted kappa by method",
        "Quadratic weighted kappa",
        output_dir,
        "figure_quadratic_weighted_kappa_comparison.png",
    )
    plot_barh(
        distance,
        "Method",
        "Distance per observation (m)",
        "Travel distance by active-sampling method",
        "Distance per observation (m)",
        output_dir,
        "figure_average_distance_traveled.png",
        value_fmt="{:.1f}",
    )

    fig, ax = plt.subplots(figsize=(7.4, 4.9), constrained_layout=True)
    for index, (_, row) in enumerate(summary.iterrows()):
        names = str(row["source_experiments"]).split(",")
        group = history[history["experiment"].isin(names)]
        if group.empty:
            continue
        curve = group.groupby("observed", as_index=False)["unobserved_accuracy"].mean()
        ax.plot(
            curve["observed"],
            curve["unobserved_accuracy"],
            color="black",
            linestyle=LINE_STYLES[index % len(LINE_STYLES)],
            marker=MARKERS[index % len(MARKERS)],
            markerfacecolor="white",
            markeredgecolor="black",
            markevery=max(1, len(curve) // 8),
            label=method_label(row),
        )
    ax.set(
        xlabel="Observed buildings",
        ylabel="Held-out accuracy",
        title="Accuracy progression during active sampling",
    )
    ax.grid(color="0.82", linestyle=":", linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
    )
    save_and_show(fig, output_dir, "figure_accuracy_progression.png")


def runtime_table(runtime_raw):
    summary = runtime_raw.groupby("Method", as_index=False).agg(
        Runs=("run_id", "nunique"),
        Nodes=("nodes", "mean"),
        milliseconds_per_observation=("milliseconds_per_observation", "mean"),
        milliseconds_per_observation_std=("milliseconds_per_observation", "std"),
        observations_per_second=("observations_per_second", "mean"),
    )
    table = pd.DataFrame({
        "Method": summary["Method"],
        "Compute (ms/obs)": summary.apply(
            lambda row: f"{row['milliseconds_per_observation']:.1f} ± "
                        f"{row['milliseconds_per_observation_std']:.1f}", axis=1,
        ),
        "Observations / second": summary["observations_per_second"].round(1),
    })
    return summary, table


def calibration_outputs(calibration_raw, predictions, n_bins=10):
    summary = calibration_raw.groupby("Method", as_index=False).agg(
        nll_mean=("multiclass_nll", "mean"),
        nll_std=("multiclass_nll", "std"),
        brier_mean=("multiclass_brier", "mean"),
        brier_std=("multiclass_brier", "std"),
        ece_mean=("top_label_ece", "mean"),
        ece_std=("top_label_ece", "std"),
        entropy_auroc_mean=("entropy_error_auroc", "mean"),
        entropy_auroc_std=("entropy_error_auroc", "std"),
    )
    table = pd.DataFrame({"Method": summary["Method"]})
    for label, mean_column, std_column in (
        ("NLL ↓", "nll_mean", "nll_std"),
        ("Brier ↓", "brier_mean", "brier_std"),
        ("ECE ↓", "ece_mean", "ece_std"),
        ("Entropy-error AUROC ↑", "entropy_auroc_mean", "entropy_auroc_std"),
    ):
        table[label] = summary.apply(
            lambda row: f"{row[mean_column]:.3f} ± {row[std_column]:.3f}", axis=1
        )

    predictions = predictions.copy()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    predictions["confidence_bin"] = pd.cut(
        predictions["confidence"], edges, include_lowest=True
    )
    reliability = predictions.groupby(
        ["Method", "confidence_bin"], observed=True, as_index=False
    ).agg(
        mean_confidence=("confidence", "mean"),
        empirical_accuracy=("correct", "mean"),
    )

    ranked = []
    for _, group in predictions.groupby("Method"):
        group = group.copy()
        group["entropy_decile"] = pd.qcut(
            group["entropy"].rank(method="first"),
            10,
            labels=np.arange(1, 11),
        ).astype(int)
        ranked.append(group)
    entropy_error = pd.concat(ranked).groupby(
        ["Method", "entropy_decile"], as_index=False
    ).agg(error_rate=("correct", lambda values: 1.0 - values.mean()))
    return summary, table, reliability, entropy_error


def plot_calibration_diagnostics(reliability, entropy_error, output_dir):
    fig, ax = plt.subplots(figsize=(7.0, 5.3), constrained_layout=True)
    for index, (method, group) in enumerate(reliability.groupby("Method")):
        ax.plot(
            group["mean_confidence"],
            group["empirical_accuracy"],
            color="black",
            linestyle=LINE_STYLES[index % len(LINE_STYLES)],
            marker=MARKERS[index % len(MARKERS)],
            markerfacecolor="white",
            markeredgecolor="black",
            label=method,
        )
    ax.plot(
        [0, 1], [0, 1],
        color="black",
        linestyle=(0, (2, 2)),
        linewidth=1.2,
        label="Perfect calibration",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Posterior confidence",
        ylabel="Empirical accuracy",
        title="Held-out posterior reliability",
    )
    ax.grid(color="0.82", linestyle=":", linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=1,
    )
    save_and_show(fig, output_dir, "figure_review_reliability_diagram.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.9), constrained_layout=True)
    for index, (method, group) in enumerate(entropy_error.groupby("Method")):
        ax.plot(
            group["entropy_decile"],
            group["error_rate"],
            color="black",
            linestyle=LINE_STYLES[index % len(LINE_STYLES)],
            marker=MARKERS[index % len(MARKERS)],
            markerfacecolor="white",
            markeredgecolor="black",
            label=method,
        )
    ax.set(
        xlabel="Posterior-entropy decile (low to high)",
        ylabel="Prediction error rate",
        title="Entropy and prediction error",
    )
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.grid(color="0.82", linestyle=":", linewidth=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=1,
    )
    save_and_show(fig, output_dir, "figure_review_entropy_error.png")


def compact_ablation_table(summary, label_col):
    """Summarize predictive performance and travel cost by ablation variant."""
    out = pd.DataFrame({"Variant": summary[label_col].astype(str)})
    out["Held-out accuracy"] = summary.apply(
        lambda row: f"{row['final_acc_mean']:.3f} ± {row['final_acc_std']:.3f}", axis=1
    )
    out["Quadratic weighted kappa"] = summary["final_quadratic_weighted_kappa_mean"].round(3)
    out["Ordinal MAE ↓"] = summary["final_ordinal_mae_mean"].round(3)
    out["Distance / observation (m)"] = summary["distance_per_obs_m_mean"].round(1)
    return out


def external_comparison_tables(
    crf_raw, gp_raw, *, include_pretraining=True, no_prior_model="uniform"
):
    """Separate the inference replacement from comparisons of complete methods."""
    gp_raw = gp_raw.copy()
    gp_raw["acquisition"] = gp_raw["acquisition"].replace({"ours": "entropy"})
    if no_prior_model not in {"uniform", "adaptive"}:
        raise ValueError("no_prior_model must be 'uniform' or 'adaptive'.")
    metrics = {
        "Held-out accuracy ↑": ("final_acc", 3),
        "QWK ↑": ("final_quadratic_weighted_kappa", 3),
        "Ordinal MAE ↓": ("final_ordinal_mae", 3),
        "Compute (ms/obs) ↓": ("milliseconds_per_observation", 1),
        "Travel (m/obs) ↓": ("distance_per_obs_m", 1),
    }
    inference_rows, paper_rows = [], []

    def metric_row(trials, regime, method):
        row = {"Initial labels": regime, "Method": method}
        for title, (column, digits) in metrics.items():
            values = trials[column]
            mean, std = values.mean(), values.std()
            row[title] = (
                "—" if pd.isna(mean) else f"{mean:.{digits}f} ± {std:.{digits}f}"
                if pd.notna(std) else f"{mean:.{digits}f}"
            )
        return row

    regimes = [("None", no_prior_model, False)]
    if include_pretraining:
        regimes.insert(0, ("20%", "dnn20", True))
    elif gp_raw["n_initial_labels"].ne(0).any():
        raise ValueError("The no-prior comparison cannot include pretrained GP trials.")
    for regime, prior, has_labels in regimes:
        crf = crf_raw[
            crf_raw["prior"].eq(prior) & crf_raw["acquisition"].eq("entropy_change")
        ].sort_values("run_id")
        gp_regime = gp_raw[gp_raw["n_initial_labels"].gt(0).eq(has_labels)]
        groups = {"entropy": crf}
        for policy in ("entropy", "mi_alk", "abmal"):
            groups[f"gp_{policy}"] = gp_regime[
                gp_regime["acquisition"].eq(policy)
            ].sort_values("run_id")
        if not has_labels:
            other_prior = "adaptive" if no_prior_model == "uniform" else "uniform"
            adaptive = crf_raw[
                crf_raw["prior"].eq(other_prior)
                & crf_raw["acquisition"].eq("entropy_change")
            ].sort_values("run_id")
            if not adaptive.empty:
                groups["adaptive"] = adaptive
        for name, trials in groups.items():
            if trials.empty or trials["run_id"].duplicated().any():
                raise ValueError(f"Expected exactly one completed trial per run for {regime=}, {name=}.")
            if not trials["n_agents"].eq(1).all():
                raise ValueError("Both comparisons require one agent for every method.")
            if not np.array_equal(trials["run_id"], crf["run_id"]):
                raise ValueError(f"Trial IDs do not match for {regime=}, {name=}.")
            if not np.array_equal(trials["obs"], crf["obs"]):
                raise ValueError(f"Observation budgets do not match for {regime=}, {name=}.")
            if name.startswith("gp_"):
                for gp_column, crf_column in (
                    ("n_initial_labels", "n_removed_pretrain_nodes"),
                    ("n_active_nodes", "n_crf_nodes"),
                ):
                    if not np.array_equal(trials[gp_column], crf[crf_column]):
                        raise ValueError(f"Field/label counts do not match for {regime=}, {name=}.")
            elif name == "adaptive":
                for column in ("n_removed_pretrain_nodes", "n_crf_nodes"):
                    if not np.array_equal(trials[column], crf[column]):
                        raise ValueError(f"Field/label counts do not match for {regime=}, {name=}.")
        crf_label = "Adaptive-unary CRF" if prior == "adaptive" else "CRF"
        inference_rows.extend([
            metric_row(crf, regime, f"{crf_label} + entropy reduction"),
            metric_row(groups["gp_entropy"], regime, "GP + entropy reduction"),
        ])
        paper_rows.append(metric_row(crf, regime, f"{crf_label} + entropy reduction"))
        if "adaptive" in groups:
            other_label = "Adaptive-unary CRF" if other_prior == "adaptive" else "Uniform-unary CRF"
            reference_row = metric_row(groups["adaptive"], regime, f"{other_label} + entropy reduction")
            paper_rows.append(reference_row)
            if no_prior_model == "adaptive":
                inference_rows.insert(len(inference_rows) - 2, reference_row)
        for policy, label in (("mi_alk", "MI-ALK"), ("abmal", "A-BMAL")):
            trials = groups[f"gp_{policy}"]
            limits = trials["external_acquisition_pool_size"]
            if limits.nunique(dropna=False) != 1:
                raise ValueError(f"Mixed acquisition pool limits for {regime=}, {policy=}.")
            limit = limits.iloc[0]
            pool = "full pool" if pd.isna(limit) else f"pool ≤ {int(limit)}"
            paper_rows.append(metric_row(trials, regime, f"{label} (GP; {pool})"))
    tables = tuple(
        pd.DataFrame(rows).set_index(["Initial labels", "Method"])
        for rows in (inference_rows, paper_rows)
    )
    if not include_pretraining:
        tables = tuple(table.droplevel("Initial labels") for table in tables)
    return tables


def parameter_selection_table(summary, baseline_key):
    """Return only the baseline and highest-accuracy parameter configurations."""
    key_columns = ["unobserved_message_weight", "graph_radius_m", "beta"]
    baseline_mask = np.logical_and.reduce([
        np.isclose(summary[column], value)
        for column, value in zip(key_columns, baseline_key)
    ])
    baseline = summary[baseline_mask].copy()
    best = summary.nlargest(1, "final_acc_mean").copy()
    selected = pd.concat([baseline, best], ignore_index=True).drop_duplicates(
        subset=key_columns
    )

    def label(row):
        key = tuple(row[column] for column in key_columns)
        role = "Baseline" if all(
            np.isclose(value, target) for value, target in zip(key, baseline_key)
        ) else "Best grid point"
        if len(selected) == 1:
            role = "Baseline and best grid point"
        return (
            f"{role} (λ={key[0]:g}, r={key[1]:g} m, β={key[2]:g})"
        )

    selected["Configuration"] = selected.apply(label, axis=1)
    return compact_ablation_table(selected, "Configuration")


def plot_parameter_grid(
    summary,
    output_dir,
    filename,
    value_col="final_acc_mean",
):
    """Draw grayscale beta × radius heatmaps, faceted by lambda."""
    lambdas = sorted(summary["unobserved_message_weight"].unique())
    radii = sorted(summary["graph_radius_m"].unique())
    betas = sorted(summary["beta"].unique())
    values = summary[value_col].to_numpy(dtype=float)
    vmin, vmax = np.nanmin(values), np.nanmax(values)

    fig = plt.figure(figsize=(7.8, 3.5))
    grid = fig.add_gridspec(
        1,
        len(lambdas) + 1,
        width_ratios=[1] * len(lambdas) + [0.065],
        left=0.08,
        right=0.92,
        bottom=0.22,
        top=0.88,
        wspace=0.16,
    )
    axes = []
    for index in range(len(lambdas)):
        sharey = axes[0] if axes else None
        axes.append(fig.add_subplot(grid[0, index], sharey=sharey))
    colorbar_ax = fig.add_subplot(grid[0, -1])

    image = None
    for ax, reliability_lambda in zip(axes, lambdas):
        facet = summary[np.isclose(summary["unobserved_message_weight"], reliability_lambda)]
        pivot = facet.pivot(index="beta", columns="graph_radius_m", values=value_col)
        matrix = pivot.reindex(index=betas, columns=radii).to_numpy(dtype=float)
        image = ax.imshow(
            matrix,
            origin="lower",
            aspect="equal",
            vmin=vmin,
            vmax=vmax,
            cmap="Greys",
        )
        ax.set_xticks(range(len(radii)), [f"{x:g}" for x in radii])
        ax.set_yticks(range(len(betas)), [f"{x:g}" for x in betas])
        ax.set_title(f"λ = {reliability_lambda:g}")
        ax.tick_params(length=0)
        for row in range(len(betas)):
            for col in range(len(radii)):
                value = matrix[row, col]
                if np.isfinite(value):
                    scaled = 0.5 if np.isclose(vmin, vmax) else (value - vmin) / (vmax - vmin)
                    ax.text(
                        col,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        color="white" if scaled > 0.58 else "black",
                        fontsize=10,
                    )

    axes[0].set_ylabel("Pairwise strength β")
    fig.supxlabel("Graph radius r (m)", y=0.06, fontsize=12)
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.set_label("Held-out accuracy", fontsize=11)
    colorbar.ax.tick_params(labelsize=9.5)
    colorbar.locator = MaxNLocator(4)
    colorbar.update_ticks()
    save_and_show(fig, output_dir, filename)
