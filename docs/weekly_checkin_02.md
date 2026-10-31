# Weekly Check-In 02

> **Update:** the numbers in this check-in come from the early command-line scripts (BERT with 3 epochs, and an XGBoost script with different settings). The final results come from the notebooks `02_baseline_xgboost.ipynb` and `03_bert_model.ipynb` and are in `weekly_checkin_03.md` and the README.

## Current Goal

Complete the BERT experiment, compare it with the XGBoost baseline, and prepare for the CARRT and evidence retrieval work.

## Completed

### 1. BERT experiment

The corrected BERT pipeline was completed using the same dataset split as the XGBoost baseline.

BERT configuration:

* Model: `bert-base-uncased`
* Maximum length: 64 tokens
* Training epochs: 3
* Learning rate: `2e-5`
* Batch size: 8
* Random seed: 42
* Class-weighted loss
* Best model selected using validation macro-F1

The test set was kept separate until the final evaluation.

### 2. BERT results

On the held-out test set (51 scenarios), BERT achieved:

* Accuracy: **96.08%**
* Macro-F1: **96.35%**
* Weighted-F1: **96.15%**

### 3. Baseline comparison

The two models used the same train, validation, and test split.

| Model            | Test Accuracy | Test Macro-F1 |
| ---------------- | ------------: | ------------: |
| TF-IDF + XGBoost |        82.35% |        81.52% |
| BERT             |        96.08% |        96.35% |

BERT performed better than the XGBoost baseline on this test split.

The improvement was:

* Accuracy: **+13.73 percentage points**
* Macro-F1: **+14.83 percentage points**

These results are only for this dataset and test split.

### 4. Validation results

BERT validation performance improved quickly:

* Epoch 1: Accuracy 90.2%, Macro-F1 90.3%
* Epoch 2: Accuracy 100%, Macro-F1 100%
* Epoch 3: Accuracy 100%, Macro-F1 100%

Because the validation set contains only 51 examples, these results should be interpreted carefully.

### 5. Error analysis

Most of the remaining BERT errors were related to the `high-risk` and `limited` categories.

The model correctly identified all 10 `prohibited` examples in the test set.

The model also had high recall for the other classes.

I will review the incorrect predictions to understand why some scenarios are difficult to classify.

### 6. Dataset limitation

The scenario labels were generated using an LLM pipeline and were not independently checked by legal experts for every example.

There may be some label noise, especially between the `limited` and `minimal` categories.

Therefore, the results should be considered experimental rather than proof that the model can make final legal decisions.

## Not Yet Completed

* Review the BERT incorrect predictions.
* Connect scenarios to relevant EU AI Act articles.
* Build the first evidence retrieval baseline.
* Start designing the CARRT component.
* Evaluate the retrieved legal evidence.

## Next Steps

1. Review BERT errors.
2. Load and inspect the `aiact-openrag` EU AI Act corpus.
3. Build a simple legal evidence retrieval system.
4. Connect the predicted risk category with relevant EU AI Act articles.
5. Begin the CARRT rule-aware extension.

## Course Scope

So far, the project has two models:

* **XGBoost:** traditional NLP baseline using TF-IDF.
* **BERT:** Transformer-based deep learning model.

The next stage is to add **legal evidence retrieval** and then develop **CARRT** as a rule-aware extension of the BERT approach.
