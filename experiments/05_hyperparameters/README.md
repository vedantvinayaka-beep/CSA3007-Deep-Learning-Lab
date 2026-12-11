# Experiment 5: Effect of Hidden Layers and Hyperparameters on ANN Performance

## Objective
Compare model capacity, learning rate, batch size, epochs and dropout, identifying underfitting and signs of overfitting.

## Dataset and preprocessing
Scikit-learn Wisconsin Diagnostic Breast Cancer dataset, 30 numeric features, 2 classes, 569 rows. Stratified split and train-only standardization; 4 ANN configurations. Educational benchmark only, not a clinical tool.

[Dataset file](dataset/breast_cancer.csv) · [Dataset details](dataset/README.md)

## Concepts and architecture
Compare A: [2], B: [32,16], C: [128,64,32], D: [128,64,32] + dropout 0.3. Sigmoid output, binary cross-entropy, Adam. Learning rates, epochs and batch sizes are in comparison.csv.

## Program
[Python source code](run.py) · [Shared ANN and metric functions](../../common.py)

From the repository root: `python run_experiments.py --experiments 5`

## Dataset samples

<img src="samples/sample_1.png" width="250" alt="Dataset sample 1"> <img src="samples/sample_2.png" width="250" alt="Dataset sample 2"> <img src="samples/sample_3.png" width="250" alt="Dataset sample 3">

## Measured test results

| Model | Accuracy | Macro F1 | Macro recall | Macro precision | Test rows |
|---|---:|---:|---:|---:|---:|---:|
| [A_small](outputs/A_small/metrics.json) | 71.05% | 71.05% | 76.09% | 75.84% | 114 |
| [B_baseline](outputs/B_baseline/metrics.json) | 94.74% | 94.40% | 94.84% | 94.03% | 114 |
| [C_deep](outputs/C_deep/metrics.json) | 95.61% | 95.35% | 96.03% | 94.83% | 114 |
| [D_dropout](outputs/D_dropout/metrics.json) | 95.61% | 95.35% | 96.03% | 94.83% | 114 |

[Comparison table](outputs/comparison.csv) · [Comparison curves](outputs/comparison_curves.png). Positive binary label is benign (1). Deep/dropout models tie on test accuracy; test data should not be used to select hyperparameters.

## Generated outputs

[Execution log](outputs/execution.log)

### A_small

[Classification report](outputs/A_small/classification_report.txt) · [Metrics CSV](outputs/A_small/metrics.csv) · [Predictions CSV](outputs/A_small/predictions.csv) · [Matrix CSV](outputs/A_small/confusion_matrix.csv)

![Confusion matrix](outputs/A_small/confusion_matrix.png)

![Learning curves](outputs/A_small/learning_curves.png)

![Metrics](outputs/A_small/metrics.png)

### B_baseline

[Classification report](outputs/B_baseline/classification_report.txt) · [Metrics CSV](outputs/B_baseline/metrics.csv) · [Predictions CSV](outputs/B_baseline/predictions.csv) · [Matrix CSV](outputs/B_baseline/confusion_matrix.csv)

![Confusion matrix](outputs/B_baseline/confusion_matrix.png)

![Learning curves](outputs/B_baseline/learning_curves.png)

![Metrics](outputs/B_baseline/metrics.png)

### C_deep

[Classification report](outputs/C_deep/classification_report.txt) · [Metrics CSV](outputs/C_deep/metrics.csv) · [Predictions CSV](outputs/C_deep/predictions.csv) · [Matrix CSV](outputs/C_deep/confusion_matrix.csv)

![Confusion matrix](outputs/C_deep/confusion_matrix.png)

![Learning curves](outputs/C_deep/learning_curves.png)

![Metrics](outputs/C_deep/metrics.png)

### D_dropout

[Classification report](outputs/D_dropout/classification_report.txt) · [Metrics CSV](outputs/D_dropout/metrics.csv) · [Predictions CSV](outputs/D_dropout/predictions.csv) · [Matrix CSV](outputs/D_dropout/confusion_matrix.csv)

![Confusion matrix](outputs/D_dropout/confusion_matrix.png)

![Learning curves](outputs/D_dropout/learning_curves.png)

![Metrics](outputs/D_dropout/metrics.png)
