import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


import argparse
import json
import random

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)
from torch.nn import CrossEntropyLoss

from src.data.preprocess import LABELS, get_class_weights, load_scenarios, split_scenarios

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 64
SEED = 42


def fix_seed(seed=SEED):
    # transformers has its own set_seed, plus torch/numpy/random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def tokenize(tokenizer, splits, max_len=MAX_LEN):
    out = {}
    for name, df in splits.items():
        ds = Dataset.from_dict({
            "text": df["text"].tolist(),
            "labels": df["label"].tolist(),
        })

        def tok(batch):
            return tokenizer(batch["text"], truncation=True, max_length=max_len)

        out[name] = ds.map(tok, batched=True, remove_columns=["text"])
    return out


def compute_metrics(pred):
    logits = pred.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=1)
    labels = pred.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
    }


class WeightedTrainer(Trainer):
    # override the loss so we can pass class weights
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device)
        loss = CrossEntropyLoss(weight=w)(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def train_bert(output_dir="results/bert", model_name=MODEL_NAME,
               max_len=MAX_LEN, seed=SEED):
    fix_seed(seed)

    splits = split_scenarios(load_scenarios(), seed=seed)
    weights = get_class_weights(splits["train"])

    label_to_id = {lab: i for i, lab in enumerate(LABELS)}
    id_to_label = {i: lab for lab, i in label_to_id.items()}

    tok = AutoTokenizer.from_pretrained(model_name)
    tokenized = tokenize(tok, splits, max_len)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
    )

    out_path = Path(output_dir)
    args = TrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=3,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        #warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=2,
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=0,
    )

    trainer = WeightedTrainer(
        class_weights=weights,
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    test_result = trainer.evaluate(tokenized["test"], metric_key_prefix="test")
    preds = trainer.predict(tokenized["test"])
    pred_labels = np.argmax(preds.predictions, axis=1)
    true_labels = splits["test"]["label"].to_numpy()

    metrics = {
        "test": test_result,
        "classification_report": classification_report(
            true_labels, pred_labels,
            labels=range(len(LABELS)),
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "label_to_id": label_to_id,
        "model_name": model_name,
        "max_length": max_len,
        "seed": seed,
        "class_weights": dict(zip(LABELS, weights.tolist())),
    }

    out_path.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_path)
    with open(out_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="results/bert")
    p.add_argument("--model-name", default=MODEL_NAME)
    p.add_argument("--max-length", type=int, default=MAX_LEN)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--tokenize-only", action="store_true",
                   help="just check tokenization, skip training")
    args = p.parse_args()

    if args.tokenize_only:
        tok = AutoTokenizer.from_pretrained(args.model_name)
        splits = split_scenarios(load_scenarios(), seed=args.seed)
        tokenized = tokenize(tok, splits, args.max_length)
        print({k: len(v) for k, v in tokenized.items()})
    else:
        train_bert(args.output_dir, args.model_name, args.max_length, args.seed)

def print_results_table(metrics):
    print("\n=== BERT Results ===\n")

    header = f"{'Split':<15} {'Accuracy':<12} {'Macro F1':<12}"
    print(header)
    print("-" * len(header))

    test = metrics["test"]

    print(
        f"{'test':<15} "
        f"{test['test_accuracy']:<12.4f} "
        f"{test['test_macro_f1']:<12.4f}"
    )

    print()
if __name__ == "__main__":
    metrics = train_bert()
    print_results_table(metrics)