import sys
from pathlib import Path

# Add project root to PYTHONPATH
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier

from src.data.preprocess import LABELS, get_class_weights, load_scenarios, split_scenarios


def train_baseline(output_dir="results/xgboost"):
    splits = split_scenarios(load_scenarios())

    vec = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )

    X_train = vec.fit_transform(splits["train"]["text"])
    y_train = splits["train"]["label"]

    # Balance the classes with sample weights
    weights = get_class_weights(splits["train"])
    sample_weights = y_train.map(dict(enumerate(weights))).to_numpy()

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(LABELS),
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)

   # Create output directory
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save baseline configuration
    config = {
        "vectorizer": {
            "type": "TF-IDF",
            "max_features": 5000,
            "ngram_range": [1, 2],
            "stop_words": "english"
        },
        "model": {
            "type": "XGBoost",
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "random_state": 42
        }
    }

    with open(out_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Evaluate validation and test sets 
    metrics = {}
    for name in ("validation", "test"):
        split = splits[name]
        preds = model.predict(vec.transform(split["text"])).astype(int)
        metrics[name] = {
            "accuracy": accuracy_score(split["label"], preds),
            "macro_f1": f1_score(
                split["label"], preds,
                average="macro",
                labels=range(len(LABELS)),
            ),
            "classification_report": classification_report(
                split["label"], preds,
                labels=range(len(LABELS)),
                target_names=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

    with open(out_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("weights:", dict(zip(LABELS, weights.round(3))))
    print(json.dumps(metrics, indent=2))
    
    return metrics


def print_results_table(metrics):
    print("\n=== Baseline Results (TF-IDF + XGBoost) ===\n")
    header = f"{'Split':<12} {'Accuracy':<12} {'Macro F1':<12}"
    print(header)
    print("-" * len(header))

    for split in ["validation", "test"]:
        acc = metrics[split]["accuracy"]
        f1 = metrics[split]["macro_f1"]
        print(f"{split:<12} {acc:<12.4f} {f1:<12.4f}")

    print("\n")



if __name__ == "__main__":
    metrics = train_baseline()
    print_results_table(metrics)
