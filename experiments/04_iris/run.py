import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import *

def run(prepare=False):
    n = 4
    base = ROOT / NAMES[n - 1]
    data, samples, out = [base / p for p in ['dataset', 'samples', 'outputs']]
    for p in (data, samples, out):
        p.mkdir(parents=True, exist_ok=True)
    d = load_iris(as_frame=True)
    df = d.frame.copy()
    df['target_name'] = df.target.map(dict(enumerate(d.target_names)))
    df.to_csv(data / 'iris.csv', index=False)
    table_samples(df[list(df.columns[:8]) + [c for c in ['target', 'target_name'] if c not in df.columns[:8]]], samples)
    if prepare:
        return
    x, v, t, y, yv, yt = split(d.data.to_numpy(), d.target.to_numpy())
    x, v, t = scale(x, v, t)
    m = build(4, [16, 8], 3)
    m.compile(optimizer=keras.optimizers.Adam(0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    fit(m, x, v, keras.utils.to_categorical(y, 3), keras.utils.to_categorical(yv, 3), 50, 16, out)
    evaluate(yt, m.predict(t, verbose=0).argmax(1), list(d.target_names), out)
if __name__ == '__main__':
    run()
