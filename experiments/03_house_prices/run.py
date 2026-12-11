import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import *

def run(prepare=False):
    n = 3
    base = ROOT / NAMES[n - 1]
    data, samples, out = [base / p for p in ['dataset', 'samples', 'outputs']]
    for p in (data, samples, out):
        p.mkdir(parents=True, exist_ok=True)
    from sklearn.model_selection import GroupShuffleSplit
    df = pd.read_csv(data / 'kc_house_data.csv')
    print('King County dataset shape:', df.shape)
    table_samples(df.drop(columns=['id', 'date', 'lat', 'long']), samples)
    if prepare:
        return
    X = df.drop(columns=['id', 'date', 'price']).to_numpy()
    Y = df.price.to_numpy() / 100000.0
    a, t = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, Y, df.id))
    a1, v1 = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X[a], Y[a], df.id.iloc[a]))
    v = a[v1]
    a = a[a1]
    assert not set(df.id.iloc[a]) & set(df.id.iloc[t]) and (not set(df.id.iloc[v]) & set(df.id.iloc[t]))
    x, vx, tx = scale(X[a], X[v], X[t])
    y, yv, yt = (Y[a], Y[v], Y[t])
    print('Train/validation/test:', len(y), len(yv), len(yt))
    m = build(X.shape[1], [64, 32], 1)
    fit(m, x, vx, y, yv, 50, 128, out)
    p = m.predict(tx, verbose=0).ravel()
    actual = yt * 100000.0
    pred = p.astype('float64') * 100000.0
    reg = {'mae_usd': mean_absolute_error(actual, pred), 'rmse_usd': float(np.sqrt(mean_squared_error(actual, pred))), 'mse_usd_squared': mean_squared_error(actual, pred), 'r2': r2_score(actual, pred), 'test_samples': len(yt)}
    print(reg)
    (out / 'regression_metrics.json').write_text(json.dumps(reg, indent=2))
    pd.DataFrame([reg]).to_csv(out / 'regression_metrics.csv', index=False)
    pd.DataFrame({'actual_usd': actual, 'predicted_usd': pred}).to_csv(out / 'price_predictions.csv', index=False)
    fig, ax = plt.subplots()
    ax.scatter(actual, pred, s=8, alpha=0.4)
    lo = min(actual.min(), pred.min())
    hi = max(actual.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], '--')
    ax.set(xlabel='Actual price (USD)', ylabel='Predicted price (USD)')
    save(out / 'actual_vs_predicted.png')
    evaluate(np.digitize(actual, [350000, 650000]), np.digitize(pred, [350000, 650000]), ['Low (<350k)', 'Mid (350k–<650k)', 'High (>=650k)'], out)
if __name__ == '__main__':
    run()
