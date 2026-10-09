"""Dataset-specific loading and label-free feature construction for CAL FIRE (DINS).

LABEL-LEAKAGE WARNING
---------------------
DINS rows are written by field inspectors during the same visit that produces the
damage label. Many columns therefore describe the *outcome* (e.g. "If Affected -
Where did fire start?", counts of damaged outbuildings/cars) or are only observable
for structures that survived to be inspected (roof/eaves/vent/siding/window fields
are typically "Unknown" for destroyed buildings, so their missingness reveals the
class). None of these exist for an uninspected building before a visit, so they must
not be used as label-free predictors in an inspection-planning experiment.

``load_calfire_data`` therefore defaults to ``feature_profile="pre_event"``: only
attributes that are knowable before any inspection (parcel/assessor data, structure
type/category, administrative geography) plus the coordinates.  The previous
behaviour is kept as ``feature_profile="legacy_all"`` ONLY so that the size of the
leak can be quantified; never report legacy_all results as a valid benchmark.

``audit_feature_leakage`` gives an empirical check of every candidate column
(missingness by class and single-column cross-validated accuracy), including the
columns kept in the pre-event profile -- run it before trusting any result.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DAMAGE_ORDER = (
    "No Damage",
    "Affected (>0-10%)",
    "Minor (10-25%)",
    "Major (25-50%)",
    "Destroyed (>50%)",
)

# ---------------------------------------------------------------------------
# Column tiers
# ---------------------------------------------------------------------------

# Knowable for an uninspected building before any visit.
PRE_EVENT_CATEGORICAL = (
    "* Structure Type",
    "Structure Category",
    "* CAL FIRE Unit",
    "County",
    "Community",
    "Battalion",
)
PRE_EVENT_NUMERIC = (
    "Assessed Improved Value (parcel)",
    "Year Built (parcel)",
)

# Directly describe the damage outcome (hard leaks).
INSPECTION_OUTCOME_CATEGORICAL = (
    "If Affected - Where did fire start?",
    "If Affected - What started fire?",
)
INSPECTION_OUTCOME_NUMERIC = (
    "# of Damaged Outbuildings < 120 SQFT",
    "# of Non Damaged Outbuildings < 120 SQFT",
    "# of Damaged or Destroyed Cars on Property",
)

# Recorded by the inspector at the damage visit (unknown/missing for destroyed
# structures, post-event judgements): not available before inspection.
INSPECTION_OBSERVED_CATEGORICAL = (
    "Hazard Type",
    "Structure Defense Actions Taken",
    "* Roof Construction",
    "* Eaves",
    "* Vent Screen",
    "* Exterior Siding",
    "* Window Pane",
    "* Deck/Porch On Grade",
    "* Deck/Porch Elevated",
    "* Patio Cover/Carport Attached to Structure",
    "* Fence Attached to Structure",
    "Distance - Propane Tank to Structure",
    "Distance - Residence to Utility/Misc Structure > 120 SQFT",
)
INSPECTION_OBSERVED_NUMERIC = (
    "# Units in Structure (if multi unit)",
)

TIERS = {
    "pre_event": PRE_EVENT_CATEGORICAL + PRE_EVENT_NUMERIC,
    "inspection_outcome": INSPECTION_OUTCOME_CATEGORICAL + INSPECTION_OUTCOME_NUMERIC,
    "inspection_observed": INSPECTION_OBSERVED_CATEGORICAL + INSPECTION_OBSERVED_NUMERIC,
}

# Backwards-compatible aliases (the legacy, leaky, column sets).
CATEGORICAL_FEATURES = (
    PRE_EVENT_CATEGORICAL + INSPECTION_OUTCOME_CATEGORICAL + INSPECTION_OBSERVED_CATEGORICAL
)
NUMERIC_FEATURES = (
    INSPECTION_OBSERVED_NUMERIC + INSPECTION_OUTCOME_NUMERIC + PRE_EVENT_NUMERIC
)

FEATURE_PROFILES = ("pre_event", "legacy_all")

UNKNOWN_TOKENS = {"", "unknown", "no data", "nodata", "missing", "none", "n/a", "na", "nan"}


def _resolve(frame, name):
    """Return the actual column name (handles the HTML-escaped '>' header variant)."""
    if name in frame.columns:
        return name
    escaped = name.replace(">", "&gt;")
    if escaped in frame.columns:
        return escaped
    return None


def _profile_columns(feature_profile, include_columns, exclude_columns):
    if feature_profile == "pre_event":
        categorical = list(PRE_EVENT_CATEGORICAL)
        numeric = list(PRE_EVENT_NUMERIC)
    elif feature_profile == "legacy_all":
        categorical = list(CATEGORICAL_FEATURES)
        numeric = list(NUMERIC_FEATURES)
    else:
        raise ValueError(f"feature_profile must be one of {FEATURE_PROFILES}.")

    exclude = set(exclude_columns)
    categorical = [c for c in categorical if c not in exclude]
    numeric = [c for c in numeric if c not in exclude]
    for column in include_columns:
        if column in INSPECTION_OUTCOME_CATEGORICAL + INSPECTION_OBSERVED_CATEGORICAL + PRE_EVENT_CATEGORICAL:
            if column not in categorical:
                categorical.append(column)
        elif column in INSPECTION_OUTCOME_NUMERIC + INSPECTION_OBSERVED_NUMERIC + PRE_EVENT_NUMERIC:
            if column not in numeric:
                numeric.append(column)
        else:
            raise ValueError(f"Unknown column requested in include_columns: {column!r}")
    return categorical, numeric


def load_calfire_data(
    data_path,
    incident="Camp",
    rare_min_count=20,
    feature_profile="pre_event",
    include_columns=(),
    exclude_columns=(),
):
    """Load all valid records for one incident and encode label-free predictors.

    Damage is mapped to five ordinal IDs. Coordinates are centered in their
    source projected coordinate system; no random row subsampling is applied.

    Parameters
    ----------
    feature_profile : {"pre_event", "legacy_all"}
        "pre_event" (default) keeps only attributes knowable before inspection.
        "legacy_all" reproduces the old, leaky feature set for comparison only.
    include_columns / exclude_columns : iterables of raw column names to add to /
        remove from the chosen profile (include_columns can re-admit a column
        you have verified is available before inspection).

    Returns the same tuple as before:
    (frame, y_true, coords_m, features, feature_cols, class_names).
    ``features.attrs`` additionally records ``feature_profile`` and
    ``dropped_columns``.
    """
    data_path = Path(data_path)
    raw = pd.read_csv(data_path, encoding="latin1", low_memory=False)
    required = {"* Damage", "x", "y"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required CAL FIRE columns: {sorted(missing)}")

    frame = raw.copy()
    if incident is not None:
        incident_col = "* Incident Name"
        if incident_col not in frame.columns:
            raise ValueError(f"{incident_col!r} is required to filter an incident.")
        frame = frame.loc[
            frame[incident_col].astype(str).str.strip().eq(str(incident).strip())
        ].copy()
    frame = frame.loc[frame["* Damage"].isin(DAMAGE_ORDER)]
    frame = frame.dropna(subset=["* Damage", "x", "y"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No valid CAL FIRE records remain after incident filtering.")

    class_to_id = {label: index for index, label in enumerate(DAMAGE_ORDER)}
    y_true = frame["* Damage"].map(class_to_id).to_numpy(dtype=int)
    class_names = ["No damage", "Affected", "Minor", "Major", "Destroyed"]
    coords_m = frame[["x", "y"]].astype(float).to_numpy(copy=True)
    if not np.isfinite(coords_m).all():
        raise ValueError("CAL FIRE coordinates must be finite after row filtering.")
    coords_m -= coords_m.mean(axis=0, keepdims=True)

    categorical_names, numeric_names = _profile_columns(
        feature_profile, tuple(include_columns), tuple(exclude_columns)
    )
    categorical_cols = [r for r in (_resolve(frame, c) for c in categorical_names) if r]
    numeric_cols = [r for r in (_resolve(frame, c) for c in numeric_names) if r]
    kept = set(categorical_cols) | set(numeric_cols)
    dropped = sorted(
        c for c in (
            _resolve(frame, n) for n in CATEGORICAL_FEATURES + NUMERIC_FEATURES
        )
        if c and c not in kept
    )

    numeric = pd.DataFrame(index=frame.index)
    for column in numeric_cols:
        numeric[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in numeric.columns:
        median = numeric[column].median()
        if pd.isna(median):
            median = 0.0
        numeric[column] = numeric[column].fillna(median)
        scale = numeric[column].std()
        if pd.isna(scale) or scale <= 0:
            scale = 1.0
        numeric[column] = (numeric[column] - numeric[column].mean()) / scale

    categorical = pd.DataFrame(index=frame.index)
    for column in categorical_cols:
        values = frame[column].fillna("Missing").astype(str).str.strip()
        values = values.where(values.ne(""), "Missing")
        counts = values.value_counts(dropna=False)
        rare = counts[counts < int(rare_min_count)].index
        categorical[column] = values.where(~values.isin(rare), "Other_rare")
    encoded = pd.get_dummies(categorical, prefix=categorical_cols, dtype=float)

    features = pd.concat([numeric.astype(float), encoded.astype(float)], axis=1)
    features = features.replace([np.inf, -np.inf], np.nan)
    for column in features.columns:
        median = features[column].median()
        features[column] = features[column].fillna(0.0 if pd.isna(median) else median)
    if features.shape[1] == 0:
        features = pd.DataFrame(index=frame.index)
    else:
        features = features.loc[:, features.nunique(dropna=False) > 1].copy()

    feature_cols = list(features.columns)
    features.attrs["feature_sources"] = {name: "building" for name in feature_cols}
    features.attrs["feature_profile"] = feature_profile
    features.attrs["dropped_columns"] = dropped
    return frame, y_true, coords_m, features, feature_cols, class_names


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------

def _tier_of(name):
    for tier, columns in TIERS.items():
        if name in columns:
            return tier
    return "other"


def audit_feature_leakage(frame, y_true, columns=None, n_splits=5, seed=0):
    """Empirical per-column leakage check on the raw (pre-encoding) columns.

    For each column reports
      * ``unknown_rate_by_class``: share of rows that are missing/"Unknown"/"No Data"
        in each damage class, and ``unknown_spread`` = max - min over classes
        (a large spread means missingness alone reveals the label);
      * ``cv_accuracy``: cross-validated accuracy of a shallow tree that sees ONLY
        that column (plus its missing indicator), and ``lift`` over the majority-class
        rate. Anything with a large lift is a candidate leak -- including columns
        in the pre-event tier (e.g. an assessed value zeroed after the fire).
    Sorted by lift, descending.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    y_true = np.asarray(y_true, dtype=int)
    majority = float(np.bincount(y_true).max() / len(y_true))
    if columns is None:
        columns = list(CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows = []
    for name in columns:
        resolved = _resolve(frame, name)
        if resolved is None:
            continue
        series = frame[resolved]
        is_numeric = name in NUMERIC_FEATURES
        if is_numeric:
            values = pd.to_numeric(series, errors="coerce")
            unknown = values.isna()
            filled = values.fillna(values.median() if values.notna().any() else 0.0)
            X = np.column_stack([filled.to_numpy(float), unknown.to_numpy(float)])
        else:
            text = series.fillna("Missing").astype(str).str.strip()
            unknown = text.str.lower().isin(UNKNOWN_TOKENS)
            counts = text.value_counts()
            text = text.where(text.map(counts) >= 20, "Other_rare")
            X = pd.get_dummies(text, dtype=float).to_numpy()
        rates = {
            int(k): float(unknown[y_true == k].mean()) if (y_true == k).any() else np.nan
            for k in range(len(DAMAGE_ORDER))
        }
        finite = [v for v in rates.values() if np.isfinite(v)]
        tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=seed)
        accuracy = float(cross_val_score(tree, X, y_true, cv=cv, scoring="accuracy").mean())
        rows.append({
            "column": name,
            "tier": _tier_of(name),
            "unknown_rate_by_class": {k: round(v, 3) for k, v in rates.items()},
            "unknown_spread": max(finite) - min(finite) if finite else np.nan,
            "cv_accuracy": accuracy,
            "majority_rate": majority,
            "lift": accuracy - majority,
        })
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


def profile_accuracy_comparison(data_path, incident, n_splits=5, seed=0):
    """Random-forest CV accuracy using each feature profile (quantifies the leak)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    rows = []
    for profile in FEATURE_PROFILES:
        _, y, coords, features, cols, _ = load_calfire_data(
            data_path, incident=incident, feature_profile=profile
        )
        X = np.column_stack([features.to_numpy(float), coords])
        model = RandomForestClassifier(
            n_estimators=120, max_depth=12, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        )
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rows.append({
            "profile": profile,
            "n_building_predictors": len(cols),
            "cv_accuracy": float(cross_val_score(model, X, y, cv=cv).mean()),
            "majority_rate": float(np.bincount(y).max() / len(y)),
        })
    return pd.DataFrame(rows)
