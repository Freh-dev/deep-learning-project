# Weekly Check-In 01

## Current Goal
Prepare the dataset and create comparable baseline and BERT experiments before starting CARRT.

## Completed

### 1. Dataset exploration
- Confirmed the repository uses `data/raw/scenarios.json`.
- Confirmed 339 labeled scenarios.
- Confirmed four labels: `high-risk`, `limited`, `minimal`, and `prohibited`.
- Checked required fields, missing values, duplicate model inputs, and text lengths.
- No missing required values or duplicate model inputs were found.

### 2. Label distribution

| Label | Count |
|---|---:|
| minimal | 99 |
| high-risk | 86 |
| limited | 84 |
| prohibited | 70 |

The classes are not perfectly balanced, so accuracy will not be the only metric. Macro-F1 and per-class recall will also be reported.

## Dataset Limitation: Label Provenance

The scenario labels were produced through an LLM generation pipeline and were not independently validated by legal experts case by case. The boundary between the `limited` and `minimal` classes may therefore contain label noise. Results for these classes should be interpreted with this limitation in mind.

### 3. Text preprocessing
Model input is built from four fields only:

- `intended_use`
- `system_type`
- `input_data`
- `domain`

Preprocessing:

- collapses whitespace and strips;
- lowercases and normalizes label strings;
- validates the schema and expected label set;
- excludes `obligations` and `related_articles` to avoid target leakage.

Since the input is text, no numeric scaling is applied.

*Correction: an earlier version of this check-in listed Unicode normalization (NFKC). It was not applied. Preprocessing only collapses whitespace and strips the text.*

### 4. Data pipeline
The same stratified split is used for both models:

- Training: 237 scenarios
- Validation: 51 scenarios
- Test: 51 scenarios

The test set is kept separate until final evaluation.

### 5. Baseline progress
The TF-IDF + XGBoost baseline runs on the shared pipeline.

Held-out **test** result of the early baseline script (n=51). These numbers are superseded by the baseline notebook (see `weekly_checkin_03.md`):

- Accuracy: 0.8431
- Macro-F1: 0.8320

### 6. BERT pipeline progress
The corrected BERT pipeline is ready to run:

- `bert-base-uncased`
- max sequence length 64 tokens
- batched tokenization
- dynamic padding
- fixed random seed
- checkpoint selection on validation macro-F1
- test set evaluated only after training

Tokenization smoke test passed on all 339 examples.

Note: an earlier BERT run used the default `LABEL_0..3` mapping and is not directly comparable; the re-run will use the shared `EXPECTED_LABELS` mapping before the final comparison.

## Not Yet Completed

- Run the corrected BERT fine-tuning experiment.
- Compare BERT and XGBoost using the same test split and metrics.
- Update the final results table with the new comparable scores.
- Design and implement CARRT after the BERT baseline is understood.

## Next Steps

1. Run BERT fine-tuning.
2. Save the validation and test metrics.
3. Compare accuracy, macro-F1, and per-class recall with XGBoost.
4. Discuss whether the BERT result supports moving to CARRT.

## Course Scope
XGBoost is the traditional baseline; BERT is a Transformer encoder (self-attention + contextual embeddings); CARRT will be a focused rule-aware extension of BERT. No CNN, RNN, or generative model is used.