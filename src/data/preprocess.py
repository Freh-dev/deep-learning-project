import json
import re
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# fields that get concatenated into the model input
TEXT_FIELDS = ["intended_use", "system_type", "input_data", "domain"]

# keep this order, label ids depend on it
LABELS = ["high-risk", "limited", "minimal", "prohibited"]

# added for notebook compatibility
EXPECTED_LABELS = LABELS

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "scenarios.json"


def clean(text):
    # collapse whitespace, strip, normalize unicode
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_text(row):
    parts = [clean(row[f]) for f in TEXT_FIELDS]
    return " ".join(parts)


def load_scenarios(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw["data"])

    # normalize the text columns
    for col in TEXT_FIELDS:
        df[col] = df[col].apply(clean)

    df["risk_level"] = df["risk_level"].apply(lambda x: clean(x).lower())

    # sanity check on labels
    bad = set(df["risk_level"]) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels: {bad}")

    df["text"] = df.apply(make_text, axis=1)

    if df["text"].duplicated().any():
        print("warning: duplicate texts found")

    # map labels to ids
    label_to_id = {lab: i for i, lab in enumerate(LABELS)}
    df["label"] = df["risk_level"].map(label_to_id)

    return df


def split_scenarios(df, test_size=0.15, val_size=0.15, seed=42):
    idx = df.index.to_numpy()

    train_idx, rest_idx = train_test_split(
        idx,
        test_size=test_size + val_size,
        stratify=df["label"],
        random_state=seed,
    )

    rest = df.loc[rest_idx]
    val_frac = val_size / (test_size + val_size)

    val_idx, test_idx = train_test_split(
        rest.index.to_numpy(),
        test_size=1 - val_frac,
        stratify=rest["label"],
        random_state=seed,
    )

    return {
        "train": df.loc[train_idx],
        "validation": df.loc[val_idx],
        "test": df.loc[test_idx],
    }


def get_class_weights(df):
    # inverse frequency weights, in LABELS order
    counts = df["label"].value_counts().reindex(range(len(LABELS)))
    weights = len(df) / (len(LABELS) * counts)
    return np.array(weights, dtype="float32")