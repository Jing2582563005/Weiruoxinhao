"""Method 3: Sym3 denoising, log wavelet scattering and grouped-CV RBF SVM.
Run: python method3_scattering_svm.py
Requires: kymatio==0.3.0, numpy, pandas, scipy, PyWavelets, scikit-learn.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
from kymatio.numpy import Scattering1D
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from method1_energy import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_method3'


def preprocess(x):
    x = x - x.mean()
    c = pywt.wavedec(x, 'sym3', level=4, mode='symmetric')
    sigma = np.median(np.abs(c[-1] - np.median(c[-1]))) / 0.6744897501960817
    threshold = sigma * np.sqrt(2 * np.log(len(x)))
    c[1:] = [np.sign(v) * np.maximum(np.abs(v)-threshold, 0) for v in c[1:]]
    return pywt.waverec(c, 'sym3', mode='symmetric')[:len(x)]


def main():
    OUT.mkdir(exist_ok=True)
    baseline = ROOT / 'results_method1'
    manifest = pd.read_csv(baseline / 'manifest.csv')
    assert manifest.groupby('group').split.nunique().max() == 1
    scattering = Scattering1D(J=6, shape=8000, Q=(1, 1), T=80, max_order=2)
    keep = scattering.meta()['order'] > 0
    names = [f'scattering_{i:02d}' for i in range(int(keep.sum()))]
    rows, values = [], []
    for i, row in manifest.iterrows():
        raw = np.fromfile(row.path, dtype='<i4').astype(float) / 2**31
        assert len(raw) >= 240000
        windows = np.stack([preprocess(x) for x in raw[:240000].reshape(30, 8000)])
        coefficients = scattering(windows)[:, keep, :]
        features = np.log(np.maximum(coefficients, 1e-12)).mean(axis=-1)
        values.append(features)
        rows.extend(dict(**row.to_dict(), start_seconds=j, end_seconds=j+1) for j in range(30))
        if (i+1) % 20 == 0:
            print(f'Extracted {i+1}/{len(manifest)} recordings', flush=True)
    frame = pd.DataFrame(rows)
    X = np.concatenate(values)
    assert np.isfinite(X).all()
    expected = pd.read_csv(baseline / 'features_predictions.csv')
    keys = ['file', 'start_seconds', 'split', 'label', 'group']
    pd.testing.assert_frame_equal(frame[keys], expected[keys])
    cal = frame.split.eq('calibration').to_numpy()
    y = frame.label.to_numpy()
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X[cal], y[cal], frame.loc[cal, 'group']))
    groups = frame.loc[cal, 'group'].to_numpy()
    for train, valid in cv:
        assert set(groups[train]).isdisjoint(groups[valid])
    model = make_pipeline(StandardScaler(), SVC(kernel='rbf'))
    search = GridSearchCV(model, {'svc__C': [0.001, 0.1, 1, 10, 50, 100, 250, 500, 750, 1000],
                                'svc__gamma': ['scale', 0.01, 0.1, 1],
                                'svc__class_weight': [None, 'balanced']},
                          scoring='balanced_accuracy', cv=cv, n_jobs=2, refit=True)
    search.fit(X[cal], y[cal])
    print('Selected using calibration groups only:', search.best_params_, flush=True)
    frame['prediction'] = search.predict(X)
    frame['score'] = search.decision_function(X)
    results = {split: metrics(p.label, p.prediction, p.score) for split, p in frame.groupby('split')}
    report = dict(sample_rate=8000, duration_seconds=30, window_seconds=1,
                  split_source=str(baseline / 'manifest.csv'), denoising='sym3 level 4, MAD universal soft threshold',
                  scattering=dict(library='kymatio 0.3.0 numpy', J=6, Q=[1,1], T=80, max_order=2,
                                  feature_count=len(names), transform='discard order 0; mean over time of log(max(S,1e-12))'),
                  implementation_note='Python adaptation, not exact MATLAB replication; T=80 samples is 0.01 seconds at 8 kHz.',
                  selection='5-fold StratifiedGroupKFold within calibration only; maximize balanced accuracy; scaler fitted within each fold; SVM decision threshold 0',
                  best_params=search.best_params_, best_cv_balanced_accuracy=search.best_score_, results=results)
    pd.DataFrame(search.cv_results_).to_csv(OUT / 'cv_search.csv', index=False)
    assignments = []
    calframe = frame.loc[cal].reset_index(drop=True)
    for fold, (_, valid) in enumerate(cv):
        assignments.extend(dict(group=g, fold=fold) for g in sorted(set(groups[valid])))
    pd.DataFrame(assignments).to_csv(OUT / 'cv_group_assignments.csv', index=False)
    manifest.to_csv(OUT / 'manifest.csv', index=False)
    pd.concat([frame, pd.DataFrame(X, columns=names)], axis=1).to_csv(OUT / 'features_predictions.csv', index=False)
    subgroups = []
    for column in ['structure', 'flow', 'noise', 'sensor', 'leak_type']:
        for value, p in frame.loc[~cal].groupby(column):
            subgroups.append(dict(dimension=column, value=value, **metrics(p.label, p.prediction, p.score)))
    pd.DataFrame(subgroups).to_csv(OUT / 'test_subgroups.csv', index=False)
    comparisons = []
    for directory in ['results_method1', 'results_method2']:
        old = json.loads((ROOT / directory / 'metrics.json').read_text(encoding='utf-8'))['results']['test']
        for key, value in results['test'].items():
            comparisons.append(dict(baseline=directory, metric=key, baseline_value=old[key], method3=value,
                                    difference=value-old[key] if value is not None and old[key] is not None else None))
    pd.DataFrame(comparisons).to_csv(OUT / 'comparison.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
