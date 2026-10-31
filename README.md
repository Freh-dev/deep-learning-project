# Fall-2026-DSBA-6165-Group-4

# AI Regulatory Risk Detection and Evidence Retrieval

**Course:** DSBA 6165 — Artificial Intelligence and Deep Learning  
**Project:** Group Project — 2 Members

---

## Team

- **Member 1:** Frehiwot Haile
- **Member 2:** June Jarvis

---

## Project Overview

This project develops an experimental deep learning system that classifies AI system descriptions into EU AI Act risk categories and retrieves supporting legal evidence.

The project compares three approaches:

1. **TF-IDF + XGBoost** — Traditional machine learning baseline.
2. **BERT** — Fine-tuned Transformer-based deep learning model.
3. **CARRT** — Planned rule-aware extension of BERT.

The overall goal is to connect AI risk classification with relevant EU AI Act legal evidence.

---

## Research Question

**Can injecting regulatory rules into a Transformer's attention mechanism (CARRT) improve risk classification on EU AI Act scenarios compared to standard fine-tuned BERT?**

---

## Course Scope

This project focuses on techniques relevant to DSBA 6165.

- **TF-IDF + XGBoost** provides a traditional machine learning baseline.
- **BERT** applies Transformer-based deep learning, tokenization, embeddings, and self-attention.
- **CARRT** is a planned rule-aware extension of the BERT architecture.

The current classification experiments focus on text-based machine learning and Transformer models. CNNs, RNNs, and generative models are not part of the current implementation.

---

## Dataset

The project uses the **AI Act Evaluation Benchmark** for risk classification.

### Dataset Contents

- **339 labeled AI system scenarios**
- **4 risk categories:**
  - High-risk: 86
  - Limited: 84
  - Minimal: 99
  - Prohibited: 70
- **137 QA pairs**
- Full EU AI Act legal text for evidence retrieval
- Approximately **933 processed legal-text chunks**

The project also uses the `faitholopade/aiact-openrag` corpus as a source of structured EU AI Act legal text for retrieval experiments.

### Important Dataset Limitation

The scenario labels were produced through an LLM generation pipeline and were not independently validated by legal experts case by case.

Therefore, some label noise may exist, particularly between the **limited** and **minimal** categories.

The model results should be treated as experimental benchmark results rather than definitive legal decisions.

---
### Data Sources and Licenses

  - AI Act Evaluation Benchmark (Davvetas et al., 2026): CC BY 4.0.
  - `faitholopade/aiact-openrag` (v1.0.0): structure, metadata and embeddings are CC BY 4.0. The EU legal text is reused under Commission Decision 2011/833/EU.
  - The MIT License applies to the code in this repository.
---
## Data Preprocessing

The model input is created from four fields:

- `intended_use`
- `system_type`
- `input_data`
- `domain`

Preprocessing includes:

- Whitespace cleanup
- Label normalization
- Schema validation
- Duplicate-input checking

The fields `obligations` and `related_articles` are excluded from the model input to avoid target leakage. These fields can be used separately for analysis and evidence retrieval.

The same deterministic stratified train/validation/test split is used for both baseline models.

| Split | Samples |
| :--- | ---: |
| Training | 237 |
| Validation | 51 |
| Test | 51 |
| **Total** | **339** |

Both models use the same saved split indices to ensure a consistent comparison.

The test set is kept separate from model training and validation-based checkpoint selection.

---

## Models

| Model | Description | Status |
| :--- | :--- | :--- |
| **Model 1** | TF-IDF + XGBoost baseline | Complete |
| **Model 2** | Fine-tuned BERT | Complete |
| **Model 3** | CARRT — Constraint-Aware Regulatory Risk Transformer | Planned |

---

## Model 1 — TF-IDF + XGBoost

The first model is a traditional machine learning baseline.

TF-IDF converts each AI system description into numerical features based on individual words and two-word phrases. XGBoost then uses a sequence of decision trees to classify the description into one of the four risk categories.

### TF-IDF Configuration

- Maximum features: 5,000
- N-grams: Unigrams and bigrams
- English stop-word removal
- Vocabulary learned from training text only

### XGBoost Configuration

- Number of estimators: 200 maximum
- Maximum tree depth: 4
- Learning rate: 0.05
- Multi-class classification
- Class weighting
- Early stopping based on validation performance

The model uses a multi-class classification objective with log-loss evaluation.

The best-performing iteration was round 51.

### XGBoost Results

| Metric | Validation | Test |
| :--- | ---: | ---: |
| Accuracy | **76.5%** | **76.5%** |
| Macro-F1 | **75.7%** | **74.0%** |

The XGBoost model provides a traditional machine learning reference point for evaluating the performance of the Transformer model.

---

## Model 2 — Fine-Tuned BERT

The second model uses the pre-trained Transformer model:

**`bert-base-uncased`**

BERT is fine-tuned on the labeled AI system scenarios to predict one of the four EU AI Act risk categories.

Unlike TF-IDF, which primarily represents text using word and phrase frequencies, BERT uses contextual language representations to capture relationships between words and their surrounding context.

### BERT Architecture

- Pre-trained BERT encoder
- 12 Transformer layers
- Hidden size: 768
- Attention heads: 12
- Classification head with four output scores
- All model parameters trainable during fine-tuning

### Training Configuration

| Setting | Value |
| :--- | :--- |
| Pre-trained model | `bert-base-uncased` |
| Maximum sequence length | 64 tokens |
| Maximum training epochs | 5 |
| Best checkpoint | Epoch 2 |
| Learning rate | 2e-5 |
| Training batch size | 8 |
| Evaluation batch size | 8 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Random seed | 42 |
| Padding | Dynamic padding |
| Loss function | Class-weighted cross-entropy |
| Checkpoint selection | Validation macro-F1 |

The model is evaluated after each training epoch. The checkpoint with the best validation macro-F1 is retained.

### BERT Validation Results

Validation set: **51 scenarios**

| Metric | Result |
| :--- | ---: |
| Accuracy | **100.00%** |
| Macro-F1 | **1.000** |
| Weighted-F1 | **1.000** |
| Correct predictions | **51 / 51** |

BERT correctly classified all 51 validation scenarios.

### BERT Test Results

Held-out test set: **51 scenarios**

| Metric | Result |
| :--- | ---: |
| Accuracy | **96.08%** |
| Macro-F1 | **96.29%** |
| Weighted-F1 | **96.08%** |
| Correct predictions | **49 / 51** |

BERT correctly classified 49 out of 51 held-out test scenarios.

The validation set was used to select the best model checkpoint. Therefore, the test results provide a more independent estimate of model performance.

Although the validation accuracy was 100%, the small dataset size means that the results should be interpreted cautiously.

---

## Baseline Model Comparison: XGBoost vs. BERT

Both models were trained and evaluated using the same stratified train, validation, and test split.

| Model | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| TF-IDF + XGBoost | 76.5% | 75.7% | 76.5% | 74.0% |
| Fine-tuned BERT | **100.0%** | **1.000** | **96.1%** | **0.963** |

BERT achieved stronger results than the traditional TF-IDF + XGBoost baseline in the current experiment.

The comparison provides an experimental benchmark before developing CARRT.

### Additional Evaluation and Limitations

Additional experiments in the BERT notebook include:

- Validation performance across five random seeds, with a mean macro-F1 of approximately 0.996.
- A shuffled-label experiment to examine whether the model may learn patterns beyond the original labels.
- Domain-based baseline comparisons.
- Initial error analysis.

The results are encouraging, but several limitations remain:

1. The dataset contains only 339 scenarios.
2. The test set contains only 51 scenarios.
3. Scenario labels were generated through an LLM pipeline and were not independently reviewed by legal experts.
4. Some wording patterns may make certain categories easier to identify.
5. Domain information may contribute to model predictions.
6. The BERT no-domain ablation remains to be evaluated.

These limitations will guide the next stage of experimentation.

---

## Model 3 — CARRT

**CARRT** stands for:

**Constraint-Aware Regulatory Risk Transformer**

CARRT is the planned improvement to the standard BERT model.

The idea is to incorporate regulatory information from the EU AI Act into the Transformer-based classification process.

The proposed architecture will explore how regulatory rules can influence attention and classification.

### Planned Architecture

```text
AI System Description
        |
        v
Text Preprocessing
        |
        v
BERT Encoder
        |
        v
Regulatory Rule Information
        |
        v
Rule-Aware Attention
        |
        v
Risk Classification
        |
        v
Predicted Risk Category
        |
        v
Supporting EU AI Act Evidence
```

CARRT will be compared with the standard BERT model to determine whether incorporating regulatory information improves classification performance.

The proposed approach will be evaluated through experiments rather than assuming that it will outperform BERT.

---

## Evidence Retrieval

In addition to risk classification, the project aims to retrieve supporting evidence from the EU AI Act.

The planned retrieval component will:

1. Take an AI system description.
2. Identify the predicted risk category.
3. Search the EU AI Act legal text.
4. Retrieve relevant legal passages or articles.
5. Link the prediction to supporting regulatory evidence.

The purpose is to make the classification process more transparent by showing relevant legal text associated with the prediction.

The retrieval component is part of the planned project development and will be evaluated separately from classification performance.

---

## Repository Structure

```text
Fall-2026-DSBA-6165-Group-4/
|
├── data/
│   ├── raw/
│   │   ├── aiact_openrag.db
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
│   ├── 01_eda_data_preparation.ipynb
│   ├── 02_baseline_xgboost.ipynb
│   └── 03_bert_model.ipynb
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

*Note: The repository structure represents the project's organization. Update it as additional scripts, notebooks, and retrieval components are added.*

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

   The reported results come from the notebooks. Run them in this order from the `notebooks/` folder:

   1. `01_eda_data_preparation.ipynb` (validates the data and saves the split in `data/processed/`)
   2. `02_baseline_xgboost.ipynb`
   3. `03_bert_model.ipynb` (needs `results/xgboost/` from step 2; a GPU is recommended)

   The shared preprocessing (`src/data/preprocess.py`):

   - Validates the 339 scenarios.
   - Cleans the text.
   - Creates the model input from the selected fields.
   - Applies the same label mapping.
   - Creates deterministic stratified train/validation/test splits.

   Both models use the same saved split indices. The test set is reserved for final evaluation.

   The scripts in `src/models/` are earlier command-line versions. They use different settings and are not used for the reported results.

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

- Validates the 339 scenarios.
- Cleans the text.
- Creates the model input from the selected fields.
- Applies the same label mapping.
- Creates deterministic stratified train/validation/test splits.

Both baseline models use the same saved split indices.

The test set is reserved for final evaluation.

The notebooks in the `notebooks/` directory document the experiments, configurations, and evaluation results.

---

## Project Timeline

| Stage | Deliverable | Due Date | Status |
| :--- | :--- | :--- | :--- |
| 1 | Team Registration | Aug 30 | Complete |
| 2 | Proposal and Research | Sep 13 | Complete |
| 3 | Data Collection and Analysis | Oct 4 | Complete |
| 4 | Baseline Model | Nov 1 | Complete |
| 5 | Final Model and Presentation | Nov 22 | Pending |
| 6 | Written Report | Dec 6 | Pending |

---

## Current Progress

### Completed

- Dataset exploration
- Data validation
- Label distribution analysis
- Text preprocessing
- Stratified train/validation/test split
- TF-IDF + XGBoost baseline
- BERT tokenization
- BERT fine-tuning
- BERT validation evaluation
- BERT test evaluation
- Initial model comparison
- Initial model error analysis

### Next Steps

1. Complete the BERT no-domain ablation experiment.
2. Investigate possible wording and domain shortcuts.
3. Prepare the EU AI Act evidence corpus.
4. Build a simple legal evidence retrieval baseline.
5. Connect risk predictions with supporting legal articles.
6. Design and implement the CARRT architecture.
7. Train and evaluate CARRT.
8. Compare CARRT against BERT and XGBoost.
9. Prepare the final presentation and written report.

---

## Project Goal

The overall goal is to develop an experimental system that combines:

**Risk Classification + Regulatory Evidence Retrieval**

The project will investigate whether incorporating regulatory rules into a Transformer model can improve risk classification while providing relevant supporting EU AI Act evidence.

The final evaluation will compare the proposed CARRT approach with the existing baseline models and examine the quality of retrieved legal evidence.

---

## References

- Davvetas, A., Papademas, M., Ziouvelou, X., & Karkaletsis, V. (2026). *AI Act Evaluation Benchmark: An Open, Transparent, and Reproducible Evaluation Dataset for NLP and RAG Systems.*
- European Union. (2024). *Regulation (EU) 2024/1689 — Artificial Intelligence Act.*
- `faitholopade/aiact-openrag` — Structured EU AI Act text corpus for retrieval experiments.

---

## License

MIT License
