# CSA3007 — Deep Learning Lab Experiments

VIT Bhopal University | ANN practicals before CAT-1

This repository contains **all five executed experiments**: complete Python source, five local datasets, 15 sample previews, actual training logs, test predictions, confusion matrices, learning curves and classification reports. Keras 3 uses the PyTorch CPU backend. No dataset downloads are required.

**Dataset substitution:** Experiment 3 uses the supplied King County housing CSV, not California Housing named in the original faculty list. Experiment 2 uses SMS text as requested in the faculty list. The price-band classification metrics are supplementary; MAE, RMSE and R² remain the primary regression metrics.

## Lab report

[Download the completed Deep Learning Lab Manual (PDF)](reports/Deep_Learning_Lab_Manual_Completed.pdf). The report includes all five experiments, source code, sample data previews, and measured evaluation results.

## Experiments

| # | Experiment / documentation | Dataset | Rows | Code |
|---|---|---|---:|---|
| 1 | [Handwritten Digit Recognition Using ANN](experiments/01_mnist/README.md) | [mnist.csv](experiments/01_mnist/dataset/mnist.csv) | 42,000 | [run.py](experiments/01_mnist/run.py) |
| 2 | [Email Spam Classification Using ANN](experiments/02_sms_spam/README.md) | [spam.csv](experiments/02_sms_spam/dataset/spam.csv) | 5,572 | [run.py](experiments/02_sms_spam/run.py) |
| 3 | [House Price Prediction Using ANN](experiments/03_house_prices/README.md) | [kc_house_data.csv](experiments/03_house_prices/dataset/kc_house_data.csv) | 21,613 | [run.py](experiments/03_house_prices/run.py) |
| 4 | [Multiclass Flower Classification Using ANN](experiments/04_iris/README.md) | [iris.csv](experiments/04_iris/dataset/iris.csv) | 150 | [run.py](experiments/04_iris/run.py) |
| 5 | [Effect of Hidden Layers and Hyperparameters on ANN Performance](experiments/05_hyperparameters/README.md) | [breast_cancer.csv](experiments/05_hyperparameters/dataset/breast_cancer.csv) | 569 | [run.py](experiments/05_hyperparameters/run.py) |

## Measured test metrics

| Experiment | Model | Accuracy | Macro F1 | Macro recall |
|---|---|---:|---:|---:|
| 1 | ANN | 96.52% | 96.49% | 96.48% |
| 2 | ANN | 97.39% | 93.84% | 91.98% |
| 3 | Price bands | 82.59% | 83.07% | 83.36% |
| 4 | ANN | 80.00% | 79.17% | 80.00% |
| 5 | A_small | 71.05% | 71.05% | 76.09% |
| 5 | B_baseline | 94.74% | 94.40% | 94.84% |
| 5 | C_deep | 95.61% | 95.35% | 96.03% |
| 5 | D_dropout | 95.61% | 95.35% | 96.03% |

For Experiment 3 the table refers to price bands (<$350k, $350k–<$650k, ≥$650k). Regression results are available in [regression_metrics.json](experiments/03_house_prices/outputs/regression_metrics.json). Macro scores give each class equal weight. Weighted scores and binary positive-class scores are also included in each metrics file.

[Full metrics summary](results_summary.csv) · [Dataset manifest and checksums](dataset_manifest.csv) · [Execution environment](execution_environment.json)

## Run the code locally

Use Python 3.11 or a compatible version and run from the extracted repository root.

```bash
python -m pip install -r requirements.txt
python run_experiments.py
```

Run a single experiment, for example: `python run_experiments.py --experiments 1`. Alternatively, run the corresponding `experiments/.../run.py`. All model and evaluation helpers are in `common.py`. All five programs were executed and all saved classification metrics were verified against their test prediction files. Results may vary across environments.

## Publish to GitHub

Create an empty **private** repository named `CSA3007-Deep-Learning-Lab` on https://github.com/new (do not initialize a README). Open the extracted folder in Git Bash or a terminal. The handwritten digit CSV is about 77 MB, larger than GitHub's browser upload limit; use Git rather than the browser.

```bash
git init
git add .
git commit -m "Complete CSA3007 ANN lab experiments"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CSA3007-Deep-Learning-Lab.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username; authenticate via Git Credential Manager or GitHub's browser sign-in if prompted. Share private repository access only with authorized faculty. Dataset redistribution terms for the supplied copies have not been verified, so review them before any public release. The optional GitHub Actions workflow can rerun the experiments but is not required for submission. It has not been tested on a hosted runner.
