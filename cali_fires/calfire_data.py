"""Dataset-specific loading and label-free feature construction for CAL FIRE."""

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

CATEGORICAL_FEATURES = (
    "* Structure Type",
    "Structure Category",
    "* CAL FIRE Unit",
    "County",
    "Community",
    "Battalion",
    "Hazard Type",
    "If Affected - Where did fire start?",
    "If Affected - What started fire?",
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

NUMERIC_FEATURES = (
    "# Units in Structure (if multi unit)",
    "# of Damaged Outbuildings < 120 SQFT",
    "# of Non Damaged Outbuildings < 120 SQFT",
    "# of Damaged or Destroyed Cars on Property",
    "Assessed Improved Value (parcel)",
    "Year Built (parcel)",
)


def load_calfire_data(data_path, incident="Camp", rare_min_count=20):
    """Load all valid records for one incident and encode label-free predictors.

    Damage is mapped to five ordinal IDs. Coordinates are centered in their
    source projected coordinate system; no random row subsampling is applied.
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
    class_names = [
        "No damage", "Affected", "Minor", "Major", "Destroyed"
    ]
    coords_m = frame[["x", "y"]].astype(float).to_numpy()
    if not np.isfinite(coords_m).all():
        raise ValueError("CAL FIRE coordinates must be finite after row filtering.")
    coords_m -= coords_m.mean(axis=0, keepdims=True)

    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in frame.columns]
    encoded_distance_header = (
        "Distance - Residence to Utility/Misc Structure &gt; 120 SQFT"
    )
    decoded_distance_header = (
        "Distance - Residence to Utility/Misc Structure > 120 SQFT"
    )
    if (
        encoded_distance_header in frame.columns
        and decoded_distance_header not in frame.columns
    ):
        categorical_cols.append(encoded_distance_header)
    numeric_cols = [c for c in NUMERIC_FEATURES if c in frame.columns]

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
    encoded = pd.get_dummies(
        categorical, prefix=categorical_cols, dtype=float
    )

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
    return frame, y_true, coords_m, features, feature_cols, class_names
