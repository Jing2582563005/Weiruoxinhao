"""Calibration-only diagnostics. Run: python analyze_calibration.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from method2_wavelet import denoise

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis_calibration'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
                     'font.size': 10, 'figure.dpi': 140})
COLORS = ['#2476b5', '#d65d39']
NAMES = ['无泄漏 NL', '泄漏 LC/CC/GL/OL']
BANDS = ['A5', 'D5', 'D4', 'D3', 'D2', 'D1']
FREQS = ['0–125', '125–250', '250–500', '500–1000', '1000–2000', '2000–4000']


def save(fig, name):
    fig.savefig(OUT / (name+'.png'), bbox_inches='tight')
    plt.close(fig)


def select_threshold(y, x):
    fp, tp, th = roc_curve(y, x, drop_intermediate=False)
    valid = np.isfinite(th)
    table = pd.DataFrame({'threshold': th[valid], 'ba': (tp[valid]+1-fp[valid])/2})
    return float(table.sort_values(['ba', 'threshold'], ascending=False).iloc[0].threshold)


def main():
    # This is the only dataset metadata input: filter before opening any RAW.
    manifest = pd.read_csv(ROOT / 'results_method1/manifest.csv')
    manifest = manifest.loc[manifest.split.eq('calibration')].copy()
    assert len(manifest) == 80 and manifest.group.nunique() == 40
    manifest.to_csv(OUT / 'calibration_files.csv', index=False, encoding='utf-8-sig')
    rows, energies, spectra = [], [], []
    for _, rec in manifest.iterrows():
        raw = np.fromfile(rec.path, dtype='<i4').astype(float)[:240000] / 2**31
        raw = raw.reshape(30, 8000)
        record_psd = []
        for start, window in enumerate(raw):
            x = window - window.mean()
            clean, sigma, threshold = denoise(window)
            rms = np.sqrt(np.mean(x*x))
            rms_clean = np.sqrt(np.mean(clean*clean))
            coeff = pywt.wavedec(x, 'db4', mode='symmetric', level=5)
            shrunk = [coeff[0]] + [np.sign(c)*np.maximum(np.abs(c)-threshold, 0) for c in coeff[1:]]
            before = np.array([np.sum(c*c) for c in coeff])
            after = np.array([np.sum(c*c) for c in shrunk])
            meta = {k: rec[k] for k in ['file', 'group', 'label', 'structure', 'leak_type', 'flow', 'noise', 'sensor']}
            rows.append(dict(**meta, start_seconds=start, rms=rms, rms_clean=rms_clean,
                             relative_energy_drop=1-rms_clean**2/rms**2, sigma=sigma,
                             shrinkage=threshold, a5_share=before[0]/before.sum(),
                             clipping_fraction=float(np.mean(np.abs(window) >= 0.9999))))
            for band, e, ec in zip(BANDS, before, after):
                energies.append(dict(**meta, start_seconds=start, band=band, energy=e,
                                     clean_energy=ec, share=e/before.sum(),
                                     clean_share=ec/after.sum()))
            f, p = welch(x, fs=8000, nperseg=4096, noverlap=2048, detrend='constant')
            _, pc = welch(clean, fs=8000, nperseg=4096, noverlap=2048, detrend='constant')
            record_psd.append(np.array([p, pc]))
        spectra.append((meta, np.mean(record_psd, axis=0)))
    data, energy = pd.DataFrame(rows), pd.DataFrame(energies)
    t1 = select_threshold(data.label, data.rms)
    t2 = select_threshold(data.label, data.rms_clean)
    data['prediction_raw'] = (data.rms >= t1).astype(int)
    data['prediction_clean'] = (data.rms_clean >= t2).astype(int)
    data.to_csv(OUT / 'window_diagnostics.csv', index=False, encoding='utf-8-sig')
    energy.to_csv(OUT / 'wavelet_energies.csv', index=False, encoding='utf-8-sig')
    # Separate class densities avoid the 4:1 class-count distortion.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(np.log10(data.rms.min()), np.log10(data.rms.max()), 40)
    for label in [0, 1]:
        part = data[data.label == label]
        axes[0].hist(np.log10(part.rms), bins=bins, density=True, alpha=.45, color=COLORS[label], label=NAMES[label])
        for col, style in [('rms', '-'), ('rms_clean', '--')]:
            values = np.sort(part[col])
            axes[1].plot(values, np.arange(1,len(values)+1)/len(values), style,
                         color=COLORS[label], label=NAMES[label]+(' 原始' if col=='rms' else ' 降噪'))
        axes[2].scatter(part.rms, part.rms_clean, s=5, alpha=.25, color=COLORS[label])
    axes[0].axvline(np.log10(t1), color='black', ls='--', label='原始RMS阈值')
    axes[0].set(xlabel='log10(RMS)', ylabel='类别内概率密度', title='两类RMS分布重叠')
    axes[1].set(xscale='log', xlabel='RMS', ylabel='累计概率', title='降噪前后累计分布')
    axes[2].plot([data.rms.min(),data.rms.max()],[data.rms.min(),data.rms.max()], 'k--')
    axes[2].set(xscale='log', yscale='log', xlabel='原始 RMS', ylabel='降噪 RMS', title='窗口逐一配对（虚线 y=x）')
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=7)
    fig.suptitle('仅阈值确定集：80文件 / 2400窗口；窗口不代表独立实验')
    fig.tight_layout(); save(fig, '01_rms')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    psd_rows, spectral_stats = [], []
    for label in [0, 1]:
        ps = np.array([p for m,p in spectra if m['label']==label])
        mean = ps.mean(axis=0)
        for j, style in [(0,'-'),(1,'--')]:
            axes[0].plot(f,10*np.log10(np.maximum(mean[j],1e-30)),style,color=COLORS[label],label=NAMES[label]+(' 原始' if j==0 else ' 降噪'))
            axes[1].plot(f,10*np.log10(np.maximum(mean[j],1e-30)),style,color=COLORS[label])
        # Normalize each recording before averaging: separate spectral shape from amplitude.
        normalized = ps[:,0,:] / np.trapezoid(ps[:,0,:],f,axis=1)[:,None]
        axes[2].plot(f,np.cumsum(normalized.mean(axis=0))/normalized.mean(axis=0).sum(),color=COLORS[label],label=NAMES[label])
        fractions = ps[:,0,f<=125].sum(axis=1)/ps[:,0].sum(axis=1)
        peak = float(f[np.argmax(mean[0])])
        spectral_stats.append(dict(label=label, peak_hz=peak, median_power_below125=float(np.median(fractions))))
        for k, freq in enumerate(f):
            psd_rows.append(dict(label=label, frequency_hz=freq, raw_psd=mean[0,k], clean_psd=mean[1,k], normalized_raw_psd=normalized[:,k].mean()))
    axes[0].set(xlabel='频率 / Hz',ylabel='PSD / dB（满量程²/Hz）',title='全频段：文件等权平均功率谱')
    axes[1].set(xlim=(0,250),xlabel='频率 / Hz',ylabel='PSD / dB',title='低频局部：0–250 Hz')
    axes[2].set(xlim=(0,500),xlabel='频率 / Hz',ylabel='归一化累计谱功率',title='每文件归一化后平均：排除幅值影响')
    axes[0].legend(fontsize=7); axes[2].legend(fontsize=8)
    fig.tight_layout(); save(fig,'02_spectra')
    pd.DataFrame(psd_rows).to_csv(OUT/'mean_psd.csv',index=False)
    # Aggregate windows to files first; summarize equal-duration files equally.
    perfile = energy.groupby(['file','label','band'])[['share','clean_share','energy','clean_energy']].mean().reset_index()
    summary = perfile.groupby(['label','band'])[['share','clean_share','energy','clean_energy']].mean().reset_index()
    summary.to_csv(OUT/'wavelet_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    pos=np.arange(6)
    for label in [0,1]:
        part=summary[summary.label==label].set_index('band').loc[BANDS]
        axes[0].bar(pos+(label-.5)*.36,part.share*100,width=.36,color=COLORS[label],label=NAMES[label])
        axes[1].plot(pos,part.energy,'o-',color=COLORS[label],label=NAMES[label]+' 原始')
        axes[1].plot(pos,part.clean_energy,'x--',color=COLORS[label],label=NAMES[label]+' 降噪')
    for ax in axes:
        ax.set_xticks(pos, [b+'\n'+freq+' Hz' for b,freq in zip(BANDS,FREQS)])
        ax.legend(fontsize=8)
    axes[0].set(ylabel='系数能量占比 / %',title='A5保留不变；频带边界为近似值')
    axes[1].set(yscale='log',ylabel='平均小波系数能量（对数轴）',title='各层降噪前后能量')
    fig.suptitle('db4 / 5层 / symmetric：边界延拓导致系数能量不严格等于时域能量')
    fig.tight_layout(); save(fig,'03_wavelet')
    # Condition effects, with one median per recording, not 30 independent points.
    filedata=data.groupby(['file','label','structure','sensor','flow','noise'],as_index=False).rms.median()
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    for ax,col in zip(axes,['structure','sensor','flow','noise']):
        categories=sorted(filedata[col].unique())
        for i,cat in enumerate(categories):
            for label in [0,1]:
                vals=filedata.loc[(filedata[col]==cat)&(filedata.label==label),'rms'].to_numpy()
                if len(vals):
                    offsets=np.linspace(-.06,.06,len(vals))
                    ax.scatter(i+(label-.5)*.3+offsets,vals,s=18,color=COLORS[label],alpha=.7)
        ax.set_xticks(range(len(categories)),categories,rotation=25)
        ax.set(yscale='log',ylabel='每文件的窗口RMS中位数',title=col)
        ax.axhline(t1,color='black',ls='--',lw=1)
    axes[0].scatter([],[],color=COLORS[0],label=NAMES[0]); axes[0].scatter([],[],color=COLORS[1],label=NAMES[1]);axes[0].legend(fontsize=7)
    fig.suptitle('工况与RMS：每点一份录音；组合分布不完全匹配，不能视为因果效应')
    fig.tight_layout();save(fig,'04_conditions')
    class_summary=data.groupby('label').agg(n=('rms','size'),rms_median=('rms','median'),rms_q25=('rms',lambda x:x.quantile(.25)),rms_q75=('rms',lambda x:x.quantile(.75)),a5_share_median=('a5_share','median'),energy_drop_median=('relative_energy_drop','median'),sigma_median=('sigma','median'))
    class_summary.to_csv(OUT/'class_summary.csv')
    condition_summary=filedata.groupby(['label','structure','sensor']).rms.median().reset_index()
    condition_summary.to_csv(OUT/'condition_summary.csv',index=False)
    report=dict(files=len(manifest),groups=manifest.group.nunique(),windows=len(data),
                threshold_raw=t1,threshold_clean=t2,auc_raw=roc_auc_score(data.label,data.rms),
                auc_clean=roc_auc_score(data.label,data.rms_clean),
                rms_spearman=float(spearmanr(data.rms,data.rms_clean).statistic),
                rms_relative_change_median=float(np.median(np.abs(data.rms_clean/data.rms-1))),
                energy_drop_median=float(data.relative_energy_drop.median()),
                prediction_changes=int((data.prediction_raw!=data.prediction_clean).sum()),
                spectra=spectral_stats,clipping_window_fraction=float((data.clipping_fraction>0).mean()))
    (OUT/'diagnostics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(class_summary.to_string());print(condition_summary.to_string(index=False));print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
