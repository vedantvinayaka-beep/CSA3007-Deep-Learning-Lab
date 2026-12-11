# Experiment 1: Handwritten Digit Recognition Using ANN

## Objective
Recognize digits 0–9.

## Dataset and preprocessing
Uploaded digit CSV: label + 784 grayscale pixel columns, 28 × 28 images. Random stratified 64/16/20 split; normalized pixel values.

[Dataset file](dataset/mnist.csv) · [Dataset details](dataset/README.md)

## Concepts and architecture
784 → 128 → 64 → 10; ReLU, Softmax, sparse categorical cross-entropy; Adam; 10 epochs, batch 256.

## Program
[Python source code](run.py) · [Shared ANN and metric functions](../../common.py)

From the repository root: `python run_experiments.py --experiments 1`

## Dataset samples

<img src="samples/sample_1.png" width="250" alt="Dataset sample 1"> <img src="samples/sample_2.png" width="250" alt="Dataset sample 2"> <img src="samples/sample_3.png" width="250" alt="Dataset sample 3">

## Measured test results

| Model | Accuracy | Macro F1 | Macro recall | Macro precision | Test rows |
|---|---:|---:|---:|---:|---:|---:|
| [ANN](outputs/metrics.json) | 96.52% | 96.49% | 96.48% | 96.51% | 8400 |

## Generated outputs

[Execution log](outputs/execution.log)

### ANN

[Classification report](outputs/classification_report.txt) · [Metrics CSV](outputs/metrics.csv) · [Predictions CSV](outputs/predictions.csv) · [Matrix CSV](outputs/confusion_matrix.csv)

![Confusion matrix](outputs/confusion_matrix.png)

![Learning curves](outputs/learning_curves.png)

![Metrics](outputs/metrics.png)
