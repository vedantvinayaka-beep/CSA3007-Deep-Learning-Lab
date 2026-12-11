import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import *

def run(prepare=False):
    n = 1
    base = ROOT / NAMES[n - 1]
    data, samples, out = [base / p for p in ['dataset', 'samples', 'outputs']]
    for p in (data, samples, out):
        p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data / 'mnist.csv', dtype=np.uint8)
    X = df.drop(columns='label').to_numpy()
    Y = df.label.to_numpy().astype(int)
    print('Dataset shape:', df.shape, flush=True)
    a, t, b, yt = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
    a, t = (a.reshape(-1, 28, 28), t.reshape(-1, 28, 28))
    for i in range(3):
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(a[i], cmap='gray')
        ax.set_title(f'MNIST actual digit: {b[i]}')
        ax.axis('off')
        save(samples / f'sample_{i + 1}.png')
    if prepare:
        return
    x, v, y, yv = train_test_split(a, b, test_size=0.2, random_state=42, stratify=b)
    x, v, t = [z.reshape(-1, 784).astype('float32') / 255 for z in (x, v, t)]
    m = build(784, [128, 64], 10)
    fit(m, x, v, y, yv, 10, 256, out)
    evaluate(yt, m.predict(t, verbose=0).argmax(1), list(map(str, range(10))), out)
if __name__ == '__main__':
    run()
