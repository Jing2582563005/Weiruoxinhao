"""Wavelet soft-thresholding + RMS, using the saved method-one split.

Run: python method2_wavelet.py
Dependencies: numpy, pandas, scikit-learn, PyWavelets.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import pywt
from sklearn.metrics import roc_curve
from method1_energy import metrics


def denoise(window):
    """Fixed db4/5-level DWT; finest-detail MAD universal soft threshold.

    The approximation is preserved; all detail levels use the same threshold.
    Noise is estimated independently in each window without using labels.
    """
    centered = window - window.mean()
    coefficients = pywt.wavedec(centered, 'db4', mode='symmetric', level=5)
    detail = coefficients[-1]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6744897501960817
    threshold = sigma * np.sqrt(2 * np.log(len(window)))
    # Explicit shrinkage also handles a zero noise estimate safely.
    shrunk = [coefficients[0]] + [np.sign(c) * np.maximum(np.abs(c) - threshold, 0)
                                  for c in coefficients[1:]]
    reconstructed = pywt.waverec(shrunk, 'db4', mode='symmetric')[:len(window)]
    return reconstructed - reconstructed.mean(), float(sigma), float(threshold)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=root / 'results_method1')
    parser.add_argument('--output', type=Path, default=root / 'results_method2')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.baseline / 'manifest.csv')
    baseline_features = pd.read_csv(args.baseline / 'features_predictions.csv')
    baseline_report = json.loads((args.baseline / 'metrics.json').read_text(encoding='utf-8'))
    if manifest.groupby('group').split.nunique().max() != 1:
        raise ValueError('Baseline manifest contains group leakage')
    rows = []
    for _, row in manifest.iterrows():
        signal = np.fromfile(row.path, dtype='<i4').astype(np.float64) / 2**31
        if len(signal) < 240000:
            raise ValueError(f'Recording shorter than 30 seconds: {row.file}')
        for start, window in enumerate(signal[:240000].reshape(30, 8000)):
            clean, sigma, shrinkage = denoise(window)
            energy = float(np.sum(clean**2))
            rows.append(dict(**row.to_dict(), start_seconds=start, end_seconds=start+1,
                             energy=energy, rms=np.sqrt(energy / 8000),
                             noise_sigma=sigma, wavelet_threshold=shrinkage))
    features = pd.DataFrame(rows)
    keys = ['file', 'start_seconds', 'split', 'label', 'group']
    pd.testing.assert_frame_equal(features[keys].reset_index(drop=True),
                                  baseline_features[keys].reset_index(drop=True))
    if not np.isfinite(features[['rms', 'energy', 'noise_sigma', 'wavelet_threshold']]).all().all():
        raise ValueError('Nonfinite wavelet features')
    calibration = features[features.split == 'calibration']
    fpr, tpr, thresholds = roc_curve(calibration.label, calibration.rms, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    candidates = pd.DataFrame(dict(threshold=thresholds[finite],
                                   balanced_accuracy=(tpr[finite] + 1-fpr[finite]) / 2))
    threshold = float(candidates.sort_values(['balanced_accuracy', 'threshold'], ascending=False).iloc[0].threshold)
    features['prediction'] = (features.rms >= threshold).astype(int)
    results = {split: metrics(part.label, part.prediction, part.rms)
               for split, part in features.groupby('split')}
    subgroups = []
    test = features[features.split == 'test']
    for column in ['structure', 'flow', 'noise', 'sensor', 'leak_type']:
        for value, part in test.groupby(column):
            subgroups.append(dict(dimension=column, value=value,
                                  **metrics(part.label, part.prediction, part.rms)))
    report = dict(sample_rate=8000, duration_seconds=30, window_seconds=1, overlap=0,
                  split_source=str((args.baseline / 'manifest.csv').resolve()),
                  wavelet='db4', level=5, extension_mode='symmetric',
                  wavelet_rule='per-window finest-detail centered MAD / 0.6744897501960817; sigma*sqrt(2*ln(8000)); soft threshold all details; retain approximation',
                  parameter_selection='fixed a priori; no test-based tuning',
                  threshold_objective=baseline_report['threshold_objective'],
                  rms_threshold=threshold, equivalent_energy_threshold=8000*threshold**2,
                  results=results)
    comparison = []
    for split in ['calibration', 'test']:
        for metric, value in results[split].items():
            old = baseline_report['results'][split][metric]
            comparison.append(dict(split=split, metric=metric, method1=old, method2=value,
                                   difference=value-old if value is not None and old is not None else None))
    subgroup_frame = pd.DataFrame(subgroups)
    subgroup_compare = pd.read_csv(args.baseline / 'test_subgroups.csv').merge(
        subgroup_frame, on=['dimension', 'value'], suffixes=('_method1', '_method2'), validate='one_to_one')
    for metric in ['accuracy', 'balanced_accuracy', 'recall', 'false_positive_rate', 'f1', 'roc_auc']:
        subgroup_compare[metric+'_difference'] = subgroup_compare[metric+'_method2'] - subgroup_compare[metric+'_method1']
    for name, frame in [('manifest', manifest), ('features_predictions', features),
                        ('threshold_candidates', candidates), ('test_subgroups', subgroup_frame),
                        ('comparison', pd.DataFrame(comparison)), ('subgroup_comparison', subgroup_compare)]:
        frame.to_csv(args.output / (name+'.csv'), index=False, encoding='utf-8-sig')
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(pd.DataFrame(comparison).to_string(index=False))
    print('Verified: identical files, splits, labels and 3600 window positions to method one.')


if __name__ == '__main__':
    main()
