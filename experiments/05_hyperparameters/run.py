import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import *

def run(prepare=False):
    n = 5
    base = ROOT / NAMES[n - 1]
    data, samples, out = [base / p for p in ['dataset', 'samples', 'outputs']]
    for p in (data, samples, out):
        p.mkdir(parents=True, exist_ok=True)
    d = load_breast_cancer(as_frame=True)
    df = d.frame.copy()
    df['target_name'] = df.target.map(dict(enumerate(d.target_names)))
    df.to_csv(data / 'breast_cancer.csv', index=False)
    table_samples(df[list(df.columns[:8]) + [c for c in ['target', 'target_name'] if c not in df.columns[:8]]], samples)
    if prepare:
        return
    x, v, t, y, yv, yt = split(d.data.to_numpy(), d.target.to_numpy())
    x, v, t = scale(x, v, t)
    configs = [('A_small', [2], 0.0001, 64, 10, 0), ('B_baseline', [32, 16], 0.001, 32, 30, 0), ('C_deep', [128, 64, 32], 0.001, 16, 40, 0), ('D_dropout', [128, 64, 32], 0.001, 16, 40, 0.3)]
    rows = []
    histories = []
    for name, units, lr, bs, epochs, drop in configs:
        folder = out / name
        folder.mkdir(exist_ok=True)
        m = build(30, units, 2, lr, drop)
        h = fit(m, x, v, y, yv, epochs, bs, folder)
        histories.append((name, h))
        metrics = evaluate(yt, (m.predict(t, verbose=0).ravel() >= 0.5).astype(int), list(d.target_names), folder)
        loss, acc = m.evaluate(t, yt, verbose=0)
        rows.append(dict(model=name, hidden_layers=str(units), learning_rate=lr, batch_size=bs, epochs=epochs, dropout=drop, train_accuracy=h['accuracy'][-1], validation_accuracy=h['val_accuracy'][-1], train_loss=h['loss'][-1], validation_loss=h['val_loss'][-1], test_loss=loss, **metrics))
    pd.DataFrame(rows).to_csv(out / 'comparison.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, h in histories:
        for ax, k in zip(axes, ['accuracy', 'loss']):
            ax.plot(range(1, len(h[k]) + 1), h['val_' + k], label=name)
            ax.set(xlabel='Epoch', ylabel='Validation ' + k)
            ax.legend()
    save(out / 'comparison_curves.png')
if __name__ == '__main__':
    run()
