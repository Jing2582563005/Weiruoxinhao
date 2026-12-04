"""Reproducible RAW hydrophone RMS baseline. Run: python method1_energy.py."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else None
    sensitivity, specificity = div(tp, tp + fn), div(tn, tn + fp)
    return dict(n=len(y), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                accuracy=div(tp + tn, len(y)), recall=sensitivity,
                specificity=specificity, false_positive_rate=div(fp, fp + tn),
                precision=div(tp, tp + fp), f1=div(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=(sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None,
                roc_auc=float(roc_auc_score(y, score)) if len(set(y)) == 2 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).parent / 'Dataset of Leak Simulations in Experimental Testbed Water Distribution System')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results_method1')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(r'^(BR|LO)_(CC|GL|LC|NL|OL)_(.+)_(NN|N)_(H[12])$')
    records = []
    for path in sorted(args.data.rglob('*.raw')):
        match = pattern.fullmatch(path.stem)
        if not match:
            continue  # Separate ambient noise recordings are not labeled pipe samples.
        structure, leak, flow, noise, sensor = match.groups()
        records.append(dict(path=str(path.resolve()), file=path.name, structure=structure,
                            leak_type=leak, flow=flow, noise=noise, sensor=sensor,
                            label=int(leak != 'NL'), group=path.stem.rsplit('_', 1)[0]))
    manifest = pd.DataFrame(records)
    if manifest.empty:
        raise ValueError('No labeled hydrophone recordings found')
    groups = manifest.drop_duplicates('group')
    # Stratification preserves each structure/leak type; H1/H2 always stay together.
    calibration, test = train_test_split(groups.group, test_size=1/3, random_state=42,
                                         stratify=groups.structure + '_' + groups.leak_type)
    manifest['split'] = np.where(manifest.group.isin(calibration), 'calibration', 'test')
    assert set(calibration).isdisjoint(test)
    rows = []
    for idx, row in manifest.iterrows():
        raw = np.fromfile(row.path, dtype='<i4').astype(np.float64) / 2**31
        if len(raw) < 240000:
            raise ValueError(f'Recording shorter than 30 seconds: {row.file}')
        manifest.loc[idx, 'original_samples'] = len(raw)
        manifest.loc[idx, 'original_seconds'] = len(raw) / 8000
        # Match supplied conversion script: first 240000 samples, 30 seconds.
        signal = raw[:240000].reshape(30, 8000)
        # Remove each window's DC offset, without amplitude normalization.
        centered = signal - signal.mean(axis=1, keepdims=True)
        energy = np.sum(centered**2, axis=1)
        rms = np.sqrt(energy / 8000)
        for window in range(30):
            rows.append(dict(**row.to_dict(), start_seconds=window,
                             end_seconds=window + 1, energy=float(energy[window]),
                             rms=float(rms[window])))
    features = pd.DataFrame(rows)
    cal = features[features.split == 'calibration']
    # Maximize balanced accuracy (Youden J) on calibration only. Prefer higher
    # threshold in a tie, reducing false alarms. Leak rule remains RMS >= threshold.
    fpr, tpr, thresholds = roc_curve(cal.label, cal.rms, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    candidates = pd.DataFrame(dict(threshold=thresholds[finite],
                                   balanced_accuracy=(tpr[finite] + 1-fpr[finite]) / 2))
    threshold = float(candidates.sort_values(['balanced_accuracy', 'threshold'], ascending=False).iloc[0].threshold)
    features['prediction'] = (features.rms >= threshold).astype(int)
    results = {split: metrics(part.label, part.prediction, part.rms)
               for split, part in features.groupby('split')}
    subgroup_rows = []
    heldout = features[features.split == 'test']
    for column in ['structure', 'flow', 'noise', 'sensor', 'leak_type']:
        for value, part in heldout.groupby(column):
            subgroup_rows.append(dict(dimension=column, value=value,
                                      **metrics(part.label, part.prediction, part.rms)))
    split_summary = manifest.groupby(['split', 'structure', 'leak_type']).agg(files=('file', 'size'), groups=('group', 'nunique')).reset_index()
    for name, frame in [('manifest', manifest), ('features_predictions', features),
                        ('split_summary', split_summary), ('threshold_candidates', candidates),
                        ('test_subgroups', pd.DataFrame(subgroup_rows))]:
        frame.to_csv(args.output / f'{name}.csv', index=False, encoding='utf-8-sig')
    report = dict(sample_rate=8000, raw_format='little-endian signed PCM32 / 2**31',
                  duration_seconds=30, window_seconds=1, overlap=0, seed=42,
                  split_unit='structure + leak type + flow + noise; paired H1/H2 grouped',
                  threshold_objective='maximum calibration balanced accuracy; higher threshold wins ties',
                  rms_threshold=threshold, equivalent_energy_threshold=8000 * threshold**2,
                  results=results)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(split_summary.to_string(index=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
