# Experiment 3: House Price Prediction Using ANN

## Objective
Predict continuous sale prices and compare predictions with actual prices.

## Dataset and preprocessing
Uploaded King County home sales CSV, used instead of faculty-listed California Housing. ID and date excluded as predictors; property IDs kept in disjoint train/validation/test groups. Target trained in $100,000 units, regression metrics reported in USD.

[Dataset file](dataset/kc_house_data.csv) · [Dataset details](dataset/README.md)

## Concepts and architecture
18 → 64 → 32 → 1; ReLU, linear output, MSE; Adam; 50 epochs, batch 128.

## Program
[Python source code](run.py) · [Shared ANN and metric functions](../../common.py)

From the repository root: `python run_experiments.py --experiments 3`

## Dataset samples

<img src="samples/sample_1.png" width="250" alt="Dataset sample 1"> <img src="samples/sample_2.png" width="250" alt="Dataset sample 2"> <img src="samples/sample_3.png" width="250" alt="Dataset sample 3">

## Measured test results

| Model | Accuracy | Macro F1 | Macro recall | Macro precision | Test rows |
|---|---:|---:|---:|---:|---:|---:|
| [Price bands](outputs/metrics.json) | 82.59% | 83.07% | 83.36% | 82.86% | 4324 |

**Regression results:** MAE $81,372.58; RMSE $131,754.00; R² 0.8757.

Classification metrics apply only to supplementary fixed price bands: below $350,000; $350,000 to below $650,000; $650,000 and above. These are not exact-price accuracy metrics. [Regression metrics](outputs/regression_metrics.json) · [Actual vs predicted prices](outputs/actual_vs_predicted.png).

## Generated outputs

[Execution log](outputs/execution.log)

### Price bands

[Classification report](outputs/classification_report.txt) · [Metrics CSV](outputs/metrics.csv) · [Predictions CSV](outputs/predictions.csv) · [Matrix CSV](outputs/confusion_matrix.csv)

![Confusion matrix](outputs/confusion_matrix.png)

![Learning curves](outputs/learning_curves.png)

![Metrics](outputs/metrics.png)
