# Experiment 4: Multiclass Flower Classification Using ANN

## Objective
Classify flowers into Setosa, Versicolor and Virginica.

## Dataset and preprocessing
Scikit-learn Iris dataset, 4 numeric features, 3 classes, 150 rows. Stratified split, train-only standardization, one-hot labels.

[Dataset file](dataset/iris.csv) · [Dataset details](dataset/README.md)

## Concepts and architecture
4 → 16 → 8 → 3; ReLU, Softmax, categorical cross-entropy; Adam; 50 epochs, batch 16.

## Program
[Python source code](run.py) · [Shared ANN and metric functions](../../common.py)

From the repository root: `python run_experiments.py --experiments 4`

## Dataset samples

<img src="samples/sample_1.png" width="250" alt="Dataset sample 1"> <img src="samples/sample_2.png" width="250" alt="Dataset sample 2"> <img src="samples/sample_3.png" width="250" alt="Dataset sample 3">

## Measured test results

| Model | Accuracy | Macro F1 | Macro recall | Macro precision | Test rows |
|---|---:|---:|---:|---:|---:|---:|
| [ANN](outputs/metrics.json) | 80.00% | 79.17% | 80.00% | 82.54% | 30 |

## Generated outputs

[Execution log](outputs/execution.log)

### ANN

[Classification report](outputs/classification_report.txt) · [Metrics CSV](outputs/metrics.csv) · [Predictions CSV](outputs/predictions.csv) · [Matrix CSV](outputs/confusion_matrix.csv)

![Confusion matrix](outputs/confusion_matrix.png)

![Learning curves](outputs/learning_curves.png)

![Metrics](outputs/metrics.png)
