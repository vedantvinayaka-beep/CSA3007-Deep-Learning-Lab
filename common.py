import os
os.environ.setdefault('KERAS_BACKEND', 'torch')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse, io, zipfile, urllib.request, json, textwrap, re, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import keras
from sklearn.datasets import load_iris, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error, r2_score
ROOT = Path(__file__).resolve().parent / 'experiments'
NAMES = ['01_mnist', '02_sms_spam', '03_house_prices', '04_iris', '05_hyperparameters']

def save(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def table_samples(df, folder):
    for i, (_, row) in enumerate(df.head(3).iterrows(), 1):
        lines = []
        for k, v in row.items():
            lines.extend(textwrap.wrap(f'{k}: {v}', width=76))
        fig, ax = plt.subplots(figsize=(9, max(2.2, 0.28 * len(lines) + 1.3)))
        ax.axis('off')
        ax.set_title(f'Dataset sample {i}', loc='left')
        ax.text(0.02, 0.94, '\n'.join(lines), transform=ax.transAxes, va='top', family='monospace', fontsize=10)
        save(folder / f'sample_{i}.png')

def split(x, y, strat=True):
    a, t, b, yt = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y if strat else None)
    a, v, b, yv = train_test_split(a, b, test_size=0.2, random_state=42, stratify=b if strat else None)
    return (a, v, t, b, yv, yt)

def scale(x, v, t):
    s = StandardScaler().fit(x)
    return [s.transform(z).astype('float32') for z in (x, v, t)]

def build(n, units, classes, lr=0.001, drop=0):
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    layers = [keras.layers.Input((n,))]
    for u in units:
        layers.append(keras.layers.Dense(u, activation='relu'))
        if drop:
            layers.append(keras.layers.Dropout(drop))
    activation, loss, metric = {1: ('linear', 'mse', 'mae'), 2: ('sigmoid', 'binary_crossentropy', 'accuracy')}.get(classes, ('softmax', 'sparse_categorical_crossentropy', 'accuracy'))
    layers.append(keras.layers.Dense(classes if classes > 2 else 1, activation=activation))
    m = keras.Sequential(layers)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=[metric])
    return m

def fit(m, x, v, y, yv, epochs, batch, out):
    h = m.fit(x, y, validation_data=(v, yv), epochs=epochs, batch_size=batch, verbose=2).history
    pd.DataFrame(h).to_csv(out / 'training_history.csv', index_label='epoch_zero_based')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k in zip(axes, ['accuracy' if 'accuracy' in h else 'mae', 'loss']):
        ax.plot(range(1, epochs + 1), h[k], label='Train')
        ax.plot(range(1, epochs + 1), h['val_' + k], label='Validation')
        ax.set(xlabel='Epoch', ylabel=k)
        ax.legend()
    save(out / 'learning_curves.png')
    return h

def evaluate(y, p, labels, out):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    ids = list(range(len(labels)))
    metrics = {'accuracy': accuracy_score(y, p), 'test_samples': len(y)}
    for avg in ('macro', 'weighted'):
        for name, fn in [('precision', precision_score), ('recall', recall_score), ('f1', f1_score)]:
            metrics[f'{name}_{avg}'] = fn(y, p, labels=ids, average=avg, zero_division=0)
    if len(labels) == 2:
        for name, fn in [('precision', precision_score), ('recall', recall_score), ('f1', f1_score)]:
            metrics[f'{name}_positive'] = fn(y, p, zero_division=0)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    pd.DataFrame([metrics]).to_csv(out / 'metrics.csv', index=False)
    report = classification_report(y, p, labels=ids, target_names=labels, zero_division=0)
    (out / 'classification_report.txt').write_text(report)
    print(report)
    cm = confusion_matrix(y, p, labels=ids)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / 'confusion_matrix.csv', index_label='actual / predicted')
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=40, colorbar=False, cmap='Blues')
    save(out / 'confusion_matrix.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(['Accuracy', 'Precision', 'Recall', 'F1'], [metrics[k] for k in ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']])
    ax.set_ylim(0, 1.1)
    ax.bar_label(bars, fmt='%.3f')
    ax.set_title('Test metrics (macro averages where applicable)')
    save(out / 'metrics.png')
    pd.DataFrame({'actual': [labels[i] for i in y], 'predicted': [labels[i] for i in p]}).to_csv(out / 'predictions.csv', index=False)
    return metrics
