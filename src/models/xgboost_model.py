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

    # balance the classes with sample weights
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

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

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


if __name__ == "__main__":
    train_baseline()