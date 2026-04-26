import json
import pathlib
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

ARTIFACTS_DIR = pathlib.Path("models/artifacts")
REFERENCE_DIR = pathlib.Path("data/reference")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COL = "label"
# Columns to always exclude from features regardless of what's in the data
ALWAYS_DROP = {"timestamp", "src_ip", "dst_ip", "src_port", "dst_port",
               "flow_id", "label"}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Return ordered list of numeric feature columns, excluding metadata."""
    cols = [
        c for c in df.columns
        if c not in ALWAYS_DROP
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols


def audit_leakage(X_train: pd.DataFrame,
                  y_train: pd.Series,
                  mi_threshold: float = 0.95) -> list[str]:
    y_enc = LabelEncoder().fit_transform(y_train)
    mi = mutual_info_classif(X_train.fillna(0), y_enc, random_state=42)

    leaky = [X_train.columns[i] for i, v in enumerate(mi) if v > mi_threshold]
    if leaky:
        print(f"⚠  Potentially leaky features (MI > {mi_threshold}): {leaky}")
        print("   Review these before training — they may not exist at inference time.")
    else:
        print(f"✓  No features exceed MI threshold of {mi_threshold}")
    return leaky



def build_pipeline(X_train: pd.DataFrame,
                   leaky_cols: list[str] | None = None) -> Pipeline:
    if leaky_cols:
        X_train = X_train.drop(columns=leaky_cols, errors="ignore")

    # Clean inf values before fitting
    X_train = X_train.replace([np.inf, -np.inf], np.nan)

    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  RobustScaler()),
    ])
    pipeline.fit(X_train)
    print(f"✓  Pipeline fitted on {len(X_train):,} rows, "
          f"{X_train.shape[1]} features")
    return pipeline

def save_artifacts(pipeline: Pipeline,
                   feature_cols: list[str],
                   X_train: pd.DataFrame,
                   y_train: pd.Series,
                   version: str = "v1",
                   leaky_cols: list[str] | None = None) -> None:

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)

    # Use only columns the pipeline was actually fitted on
    pipeline_cols = [c for c in feature_cols
                     if c not in (leaky_cols or [])]

    # Save pipeline
    pkl_path = ARTIFACTS_DIR / f"pipeline_{version}.pkl"
    joblib.dump(pipeline, pkl_path)
    print(f"  pipeline → {pkl_path}")

    # Save correct feature columns
    cols_path = ARTIFACTS_DIR / "feature_cols.json"
    with open(cols_path, "w") as f:
        json.dump(pipeline_cols, f, indent=2)
    print(f"  feature_cols → {cols_path}")

    # Transform using clean pipeline columns
    X_clean = X_train[pipeline_cols].replace(
        [np.inf, -np.inf], np.nan
    )
    X_transformed = pipeline.transform(X_clean)
    X_transformed = np.nan_to_num(
        X_transformed, nan=0.0, posinf=0.0, neginf=0.0
    )

    stats = {
        "feature_cols": pipeline_cols,
        "medians": np.median(X_transformed, axis=0).tolist(),
        "iqrs": (np.percentile(X_transformed, 75, axis=0) -
                 np.percentile(X_transformed, 25, axis=0)).tolist(),
        "class_distribution": y_train.value_counts(
            normalize=True).round(4).to_dict(),
    }
    stats_path = REFERENCE_DIR / "train_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  train_stats → {stats_path}")




def load_pipeline(version: str = "v1") -> tuple[Pipeline, list[str]]:
    """Load the saved pipeline and feature column list for inference."""
    pipeline = joblib.load(ARTIFACTS_DIR / f"pipeline_{version}.pkl")
    with open(ARTIFACTS_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)
    return pipeline, feature_cols