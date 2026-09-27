# Fall-2026-DSBA-6165-Group-4

# AI Regulatory Risk Detection and Evidence Retrieval

**DSBA 6165: Artificial Intelligence and Deep Learning**
**Project:** Group Project — 2 Members

## Team

* **Member 1:** Frehiwot Haile
* **Member 2:** June Jarvis

---

## Project Overview

This project develops a deep learning system that classifies AI system descriptions into EU AI Act risk categories and retrieves supporting legal evidence.

The project compares three approaches:

1. **TF-IDF + XGBoost** — traditional machine learning baseline
2. **BERT** — fine-tuned Transformer model
3. **CARRT** — planned rule-aware extension of BERT

The final goal is to connect risk classification with relevant EU AI Act legal evidence.

---

## Research Question

**Can injecting regulatory rules into a Transformer's attention mechanism (CARRT) improve risk classification on EU AI Act scenarios compared to standard fine-tuned BERT?**

---

## Course Scope

This project stays within the main topics covered in DSBA 6165.

* **TF-IDF + XGBoost** provides the traditional machine learning baseline.
* **BERT** applies Transformer-based deep learning, embeddings, and self-attention.
* **CARRT** is a focused rule-aware extension of the BERT attention mechanism.

The classification experiment does not use CNNs, RNNs, or generative models.

---

## Dataset

The project uses the **AI Act Evaluation Benchmark** for risk classification.

### Dataset Contents

* **339 labeled AI system scenarios**
* **4 risk categories:**

  * High-risk: 86
  * Limited: 84
  * Minimal: 99
  * Prohibited: 70
* **137 QA pairs**
* Full EU AI Act legal text for evidence retrieval
* Approximately **933 processed legal-text chunks**

The project also uses the `faitholopade/aiact-openrag` corpus as a source of structured EU AI Act legal text for retrieval experiments.

### Important Dataset Limitation

The scenario labels were produced through an LLM generation pipeline and were not independently validated by legal experts case by case.

Therefore, some label noise may exist, particularly between the **limited** and **minimal** categories. Results should be treated as experimental and not as final legal decisions.

---

## Data Preprocessing

The model input is created from four fields:

* `intended_use`
* `system_type`
* `input_data`
* `domain`

Preprocessing includes:

* Unicode normalization
* Whitespace cleanup
* Label normalization
* Schema validation
* Duplicate-input checking

The fields `obligations` and `related_articles` are excluded from the model input to avoid target leakage.

The same deterministic stratified split is used for both models:

| Split      | Samples |
| :--------- | ------: |
| Training   |     237 |
| Validation |      51 |
| Test       |      51 |
| **Total**  | **339** |

The test set is kept separate until final evaluation.

---

## Models

| Model       | Description                                          | Status   |
| :---------- | :--------------------------------------------------- | :------- |
| **Model 1** | TF-IDF + XGBoost baseline                            | Complete |
| **Model 2** | Fine-tuned BERT                                      | Complete |
| **Model 3** | CARRT — Constraint-Aware Regulatory Risk Transformer | Planned  |

---

## Model 1 — TF-IDF + XGBoost

The baseline converts the scenario text into TF-IDF features using:

* Maximum features: 5,000
* N-grams: unigrams and bigrams
* English stop-word removal

The XGBoost classifier uses:

* 200 estimators
* Maximum depth: 4
* Learning rate: 0.05
* Multi-class classification
* Class weighting

The baseline provides a traditional machine learning reference point for evaluating the Transformer model.

---

## Model 2 — Fine-Tuned BERT

The second model uses:

**`bert-base-uncased`**

Configuration:

* Maximum sequence length: 64 tokens
* Training epochs: 3
* Learning rate: 2e-5
* Batch size: 8
* Weight decay: 0.01
* Fixed random seed: 42
* Dynamic padding
* Validation macro-F1 for checkpoint selection
* Class-weighted loss

### BERT Test Results

Held-out test set: **51 scenarios**

| Metric      |       BERT |
| :---------- | ---------: |
| Accuracy    | **96.08%** |
| Macro-F1    | **96.35%** |
| Weighted-F1 | **96.15%** |

Per-class F1:

| Risk Category |     F1 |
| :------------ | -----: |
| High-risk     | 0.9286 |
| Limited       | 0.9600 |
| Minimal       | 0.9655 |
| Prohibited    | 1.0000 |

Because the test set contains only 51 examples, these results should not be interpreted as evidence of general performance on all AI systems.

---

## Baseline vs. BERT

Using the current comparable experiment:

| Model            | Test Accuracy | Test Macro-F1 |
| :--------------- | ------------: | ------------: |
| TF-IDF + XGBoost |    **82.35%** |    **81.52%** |
| Fine-tuned BERT  |    **96.08%** |    **96.35%** |

BERT provides the stronger result on this particular held-out test split.

The comparison is used as an experimental benchmark before developing CARRT.

---

## Model 3 — CARRT

**CARRT** stands for:

**Constraint-Aware Regulatory Risk Transformer**

CARRT is the planned improvement to the standard BERT model.

The idea is to incorporate regulatory information from the EU AI Act into the Transformer-based classification process.

The planned workflow is:

```text
AI System Description
        ↓
Text Preprocessing
        ↓
BERT Encoder
        ↓
Regulatory Rule Information
        ↓
Rule-Aware Attention
        ↓
Risk Classification
        ↓
Predicted Risk Category
        ↓
Supporting EU AI Act Evidence
```

CARRT will be compared with the standard BERT model to determine whether regulatory information improves classification performance.

---

## Evidence Retrieval

In addition to classification, the project will retrieve supporting EU AI Act evidence.

The retrieval component will:

1. Take the AI system description.
2. Identify the predicted risk category.
3. Search the EU AI Act text.
4. Retrieve relevant legal passages.
5. Link the prediction to supporting regulatory evidence.

This is intended to make the classification more explainable by showing the legal text associated with the prediction.

---

## Repository Structure

```text
Fall-2026-DSBA-6165-Group-4/
│
├── data/
│   ├── raw/
│   │   ├── scenarios.json
│   │   └── qa_pairs.json
│   │
│   └── processed/
│
├── docs/
│   └── weekly_checkins/
│
├── models/
│
├── notebooks/
│   └── 01_eda_data_preparation.ipynb
│
├── presentations/
│
├── reports/
│
├── results/
│
├── src/
│   ├── data/
│   │   └── preprocess.py
│   │
│   ├── models/
│   │   ├── xgboost_model.py
│   │   └── bert_model.py
│   │
│   ├── training/
│   │
│   └── utils/
│
├── requirements.txt
└── README.md
```

---

## Requirements

The project uses Python 3.11.

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

---

## Reproducible Workflow

Run commands from the repository root.

### Load and validate the dataset

```powershell
.\.venv\Scripts\python.exe -m src.data.load_benchmark
```

### Run the XGBoost baseline

```powershell
.\.venv\Scripts\python.exe -m src.models.xgboost_model
```

### Test BERT tokenization

```powershell
.\.venv\Scripts\python.exe -m src.models.bert_model --tokenize-only
```

### Train BERT

```powershell
.\.venv\Scripts\python.exe -m src.models.bert_model
```

The shared preprocessing pipeline:

* validates the 339 scenarios;
* cleans the text;
* creates the model input;
* applies the same label mapping;
* creates deterministic stratified train/validation/test splits.

The test set is reserved for final evaluation.

---

## Project Timeline

| Stage | Deliverable                | Due Date | Status      |
| :---- | :------------------------- | :------- | :---------- |
| 1     | Team Registration          | Aug 30   | Complete    |
| 2     | Proposal                   | Sep 13   | Complete    |
| 3     | EDA Notebook               | Oct 4    | In Progress |
| 4     | Baseline Model             | Nov 1    | In Progress |
| 5     | Final Model + Presentation | Nov 22   | Pending     |
| 6     | Written Report             | Dec 6    | Pending     |

---

## Current Progress

### Completed

* Dataset exploration
* Data validation
* Label distribution analysis
* Text preprocessing
* Stratified train/validation/test split
* TF-IDF + XGBoost baseline
* BERT tokenization
* BERT fine-tuning
* BERT test evaluation
* Initial model comparison

### Next Steps

1. Perform BERT error analysis.
2. Inspect misclassified scenarios.
3. Prepare the EU AI Act evidence corpus.
4. Build a simple legal evidence retrieval baseline.
5. Connect risk predictions with supporting legal articles.
6. Design the CARRT architecture.
7. Train and evaluate CARRT.
8. Compare BERT and CARRT.
9. Prepare the final presentation and report.

---

## Project Goal

The overall goal is to develop an experimental system that combines:

**Risk Classification + Regulatory Evidence Retrieval**

The project will investigate whether incorporating regulatory rules into a Transformer model can improve risk classification while also providing supporting EU AI Act evidence.

---

## References

* Davvetas, A., Papademas, M., Ziouvelou, X., & Karkaletsis, V. (2026). *AI Act Evaluation Benchmark: An Open, Transparent, and Reproducible Evaluation Dataset for NLP and RAG Systems.*
* European Union. (2024). *Regulation (EU) 2024/1689 — Artificial Intelligence Act.*
* `faitholopade/aiact-openrag` — structured EU AI Act text corpus for retrieval experiments.

---

## License

MIT License
