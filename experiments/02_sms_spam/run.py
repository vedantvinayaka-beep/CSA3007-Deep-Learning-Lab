import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import *

def run(prepare=False):
    n = 2
    base = ROOT / NAMES[n - 1]
    data, samples, out = [base / p for p in ['dataset', 'samples', 'outputs']]
    for p in (data, samples, out):
        p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data / 'spam.csv', encoding='latin1')[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    print('Raw SMS rows:', len(df))
    sample = pd.concat([df[df.label == 'ham'].head(2), df[df.label == 'spam'].head(1)]).copy()
    sample['message'] = sample.message.map(lambda t: re.sub('https?://\\S+|www\\.\\S+|\\b\\S+@\\S+\\b|\\d{4,}', '[redacted]', str(t)))
    table_samples(sample, samples)
    if prepare:
        return
    df = df.dropna().drop_duplicates(subset='message')
    print('Unique messages:', len(df))
    x, v, t, y, yv, yt = split(df.message, df.label.map({'ham': 0, 'spam': 1}).to_numpy())
    tf = TfidfVectorizer(max_features=3000, stop_words='english').fit(x)
    x, v, t = [tf.transform(z).toarray().astype('float32') for z in (x, v, t)]
    m = build(x.shape[1], [128, 64], 2, drop=0.3)
    fit(m, x, v, y, yv, 10, 64, out)
    evaluate(yt, (m.predict(t, verbose=0).ravel() >= 0.5).astype(int), ['Ham', 'Spam'], out)
if __name__ == '__main__':
    run()
