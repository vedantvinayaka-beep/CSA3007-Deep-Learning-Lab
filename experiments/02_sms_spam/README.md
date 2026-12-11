# Experiment 2: Email Spam Classification Using ANN

## Objective
Classify SMS messages as ham or spam (proxy for email classification).

## Dataset and preprocessing
Uploaded SMS CSV: v1 = label, v2 = message; unused extra columns removed. Duplicate messages removed before stratified split. TF-IDF fitted only on training text. Sample previews redact obvious contact numbers/links.

[Dataset file](dataset/spam.csv) · [Dataset details](dataset/README.md)

## Concepts and architecture
TF-IDF (up to 3,000 features) → 128 → 64 → 1; ReLU, dropout 0.3, sigmoid, binary cross-entropy; Adam; 10 epochs, batch 64.

## Program
[Python source code](run.py) · [Shared ANN and metric functions](../../common.py)

From the repository root: `python run_experiments.py --experiments 2`

## Dataset samples

<img src="samples/sample_1.png" width="250" alt="Dataset sample 1"> <img src="samples/sample_2.png" width="250" alt="Dataset sample 2"> <img src="samples/sample_3.png" width="250" alt="Dataset sample 3">

## Measured test results

| Model | Accuracy | Macro F1 | Macro recall | Macro precision | Test rows |
|---|---:|---:|---:|---:|---:|---:|
| [ANN](outputs/metrics.json) | 97.39% | 93.84% | 91.98% | 95.94% | 1034 |

## Generated outputs

[Execution log](outputs/execution.log)

### ANN

[Classification report](outputs/classification_report.txt) · [Metrics CSV](outputs/metrics.csv) · [Predictions CSV](outputs/predictions.csv) · [Matrix CSV](outputs/confusion_matrix.csv)

![Confusion matrix](outputs/confusion_matrix.png)

![Learning curves](outputs/learning_curves.png)

![Metrics](outputs/metrics.png)
