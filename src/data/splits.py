

import pathlib
import json
import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = pathlib.Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def time_split(df: pd.DataFrame,
               timestamp_col: str = "timestamp",
               train_frac: float = 0.70,
               val_frac: float = 0.15,
               label_col: str = "label",
               version: str = "v1") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
   
    if timestamp_col not in df.columns:
        raise ValueError(
            f"Column '{timestamp_col}' not found. "
            "Use stratified_split() if there is no timestamp."
        )

    df = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))

    train = df.iloc[:i1].copy()
    val   = df.iloc[i1:i2].copy()
    test  = df.iloc[i2:].copy()

    _save_and_report(train, val, test, label_col, version)
    return train, val, test


def stratified_split(df: pd.DataFrame,
                     label_col: str = "label",
                     val_frac: float = 0.15,
                     test_frac: float = 0.15,
                     random_state: int = 42,
                     version: str = "v1") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    tr_val, test = train_test_split(
        df, test_size=test_frac,
        stratify=df[label_col], random_state=random_state
    )
    # Recalculate val fraction relative to the tr_val pool
    val_adjusted = val_frac / (1.0 - test_frac)
    train, val = train_test_split(
        tr_val, test_size=val_adjusted,
        stratify=tr_val[label_col], random_state=random_state
    )

    _save_and_report(train, val, test, label_col, version)
    return train, val, test


def _save_and_report(train: pd.DataFrame,
                     val: pd.DataFrame,
                     test: pd.DataFrame,
                     label_col: str,
                     version: str) -> None:
    """Save splits to parquet and print a size / balance report."""
    for name, split in [("train", train), ("val", val), ("test", test)]:
        path = PROCESSED_DIR / f"{name}.parquet"
        split.to_parquet(path, index=False)
        print(f"  saved {name:5s}: {len(split):>7,} rows  →  {path}")

    # Save split metadata for reproducibility
    meta = {
        "version": version,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "class_distribution": {
            split_name: split[label_col].value_counts(normalize=True)
                                        .round(4).to_dict()
            for split_name, split in [("train", train), ("val", val), ("test", test)]
        }
    }
    meta_path = PROCESSED_DIR / f"split_meta_{version}.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n  metadata → {meta_path}")

    # Sanity check: warn if any class is missing from val or test
    train_classes = set(train[label_col].unique())
    for name, split in [("val", val), ("test", test)]:
        missing = train_classes - set(split[label_col].unique())
        if missing:
            print(f"\n  ⚠  Classes missing from {name}: {missing}")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the saved parquet splits. Use this in all training notebooks."""
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val   = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test  = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    return train, val, test