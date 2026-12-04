"""Calibration-only nested grouped CV for RMS and spectral energy ratios.
Run: python compare_band_ratios_cv.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from method1_energy import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'band_ratio_cv'
EDGES = [0, 15, 30, 60, 125, 250, 500, 1000, 2000, 4000]
SETTINGS = {'pooled': [], 'architecture': ['structure'],
            'architecture_sensor': ['structure', 'sensor']}
TITLES = {'pooled': '合并', 'architecture': '分架构', 'architecture_sensor': '分架构和传感器'}


def best_threshold(y, score):
    """Exact maximum balanced accuracy including both constant predictions.
    Ties prefer a larger threshold; score >= threshold means positive.
    """
    order = np.argsort(-score, kind='stable')
    s, labels = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s)-1]
    tp = np.cumsum(labels)[ends]
    fp = ends+1-tp
    ba = np.r_[.5, .5*(tp/y.sum()+1-fp/(len(y)-y.sum()))]
    thresholds = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    i = int(np.argmax(ba))
    return float(thresholds[i])


def group_folds(frame, n, seed):
    groups = frame[['group', 'structure', 'label']].drop_duplicates('group').reset_index(drop=True)
    strata = groups.structure + '_' + groups.label.astype(str)
    cv = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    folds = []
    for train, valid in cv.split(groups, strata):
        train_groups, valid_groups = set(groups.iloc[train].group), set(groups.iloc[valid].group)
        assert train_groups.isdisjoint(valid_groups)
        folds.append((np.flatnonzero(frame.group.isin(train_groups)),
                      np.flatnonzero(frame.group.isin(valid_groups))))
    return folds


def partitions(frame, columns):
    if not columns:
        return [('all', np.arange(len(frame)))]
    return [(str(key), np.asarray(index)) for key,index in
            frame.groupby(columns, sort=True).indices.items()]


def features(manifest):
    rows = []
    for _, rec in manifest.iterrows():
        raw = np.fromfile(rec.path, dtype='<i4').astype(float)[:240000]/2**31
        for start,x in enumerate(raw.reshape(30,8000)):
            x = x-x.mean()
            f,p = welch(x,fs=8000,nperseg=4096,noverlap=2048,detrend='constant')
            energies = np.array([p[(f>=lo)&((f<hi) if hi<4000 else (f<=hi))].sum()
                                 for lo,hi in zip(EDGES[:-1],EDGES[1:])])
            row = {key:rec[key] for key in ['file','group','structure','sensor','label','leak_type','flow','noise']}
            row.update(start_seconds=start, rms=np.sqrt(np.mean(x*x)))
            for i,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:])):
                row[f'share_{lo}_{hi}'] = energies[i]/max(energies.sum(),1e-30)
                for j in range(i+1,len(energies)):
                    row[f'ratio_{lo}_{hi}__{EDGES[j]}_{EDGES[j+1]}'] = energies[i]/max(energies[j],1e-30)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'figure.dpi':150})
    manifest=pd.read_csv(ROOT/'results_method1/manifest.csv')
    manifest=manifest[manifest.split=='calibration'].copy()
    assert len(manifest)==80 and manifest.group.nunique()==40
    manifest.to_csv(OUT/'calibration_files.csv',index=False,encoding='utf-8-sig')
    data=features(manifest)
    data.to_csv(OUT/'features.csv',index=False,encoding='utf-8-sig')
    ratio_columns=[c for c in data if c.startswith(('share_','ratio_'))]
    outer=group_folds(data,4,42)
    all_predictions, selections, fold_records, search_records = [],[],[],[]
    assignments=[]
    for fold,(train_idx,valid_idx) in enumerate(outer,1):
        train=data.iloc[train_idx].reset_index(drop=True)
        valid=data.iloc[valid_idx].reset_index(drop=True)
        assignments.extend(dict(group=g,outer_fold=fold) for g in valid.group.unique())
        inner=group_folds(train,3,100+fold)
        for setting,columns in SETTINGS.items():
            for method in ['rms','band_ratio']:
                pred=np.full(len(valid),-1,dtype=int)
                for key,train_local in partitions(train,columns):
                    part=train.iloc[train_local]
                    # Match the same known architecture/sensor stratum in validation.
                    mask=np.ones(len(valid),dtype=bool)
                    for column in columns:
                        mask &= valid[column].eq(part.iloc[0][column]).to_numpy()
                    valid_local=np.flatnonzero(mask)
                    candidates=[('rms',1)] if method=='rms' else [(c,d) for c in ratio_columns for d in [1,-1]]
                    best=None
                    for column,direction in candidates:
                        inner_true,inner_pred=[],[]
                        for it,iv in inner:
                            tr=np.intersect1d(train_local,it); va=np.intersect1d(train_local,iv)
                            y=train.iloc[tr].label.to_numpy()
                            assert len(np.unique(y))==2
                            threshold=best_threshold(y,direction*train.iloc[tr][column].to_numpy())
                            inner_true.extend(train.iloc[va].label)
                            inner_pred.extend((direction*train.iloc[va][column].to_numpy()>=threshold).astype(int))
                        ba=balanced_accuracy_score(inner_true,inner_pred)
                        search_records.append(dict(outer_fold=fold,setting=setting,method=method,stratum=key,feature=column,direction=direction,inner_ba=ba))
                        if best is None or ba>best[0]+1e-12:
                            best=(ba,column,direction)
                    ba,column,direction=best
                    threshold=best_threshold(part.label.to_numpy(),direction*part[column].to_numpy())
                    pred[valid_local]=(direction*valid.iloc[valid_local][column].to_numpy()>=threshold).astype(int)
                    selections.append(dict(outer_fold=fold,setting=setting,method=method,stratum=key,
                                           feature=column,direction=direction,threshold_on_signed_feature=threshold,
                                           inner_ba=ba,train_groups=part.group.nunique(),
                                           normal_train_groups=part[part.label==0].group.nunique()))
                assert (pred>=0).all()
                m=metrics(valid.label,pred,pred)
                m.pop('roc_auc')  # hard predictions from different models are not comparable scores
                fold_records.append(dict(outer_fold=fold,setting=setting,method=method,**m))
                out=valid[['file','group','structure','sensor','label','start_seconds']].copy()
                out['prediction']=pred;out['outer_fold']=fold;out['setting']=setting;out['method']=method
                all_predictions.append(out)
        print(f'Completed outer fold {fold}/4',flush=True)
    predictions=pd.concat(all_predictions,ignore_index=True)
    summary=[]
    for (setting,method),part in predictions.groupby(['setting','method']):
        assert len(part)==2400 and not part.duplicated(['file','start_seconds']).any()
        m=metrics(part.label,part.prediction,part.prediction);m.pop('roc_auc')
        file_votes=part.groupby(['file','label'],as_index=False).prediction.mean()
        file_pred=(file_votes.prediction>=.5).astype(int)
        summary.append(dict(setting=setting,method=method,**m,
                            file_balanced_accuracy=balanced_accuracy_score(file_votes.label,file_pred)))
    summary=pd.DataFrame(summary)
    folds=pd.DataFrame(fold_records)
    for name,frame in [('oof_predictions',predictions),('summary',summary),('fold_metrics',folds),
                       ('selected_models',pd.DataFrame(selections)),('inner_search',pd.DataFrame(search_records)),
                       ('outer_group_assignments',pd.DataFrame(assignments))]:
        frame.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,metric,title in zip(axes,['balanced_accuracy','recall','false_positive_rate'],['平衡准确率（越高越好）','泄漏召回率（越高越好）','误报率（越低越好）']):
        for j,method in enumerate(['rms','band_ratio']):
            vals=[summary[(summary.setting==s)&(summary.method==method)][metric].iloc[0] for s in SETTINGS]
            x=np.arange(3)+(j-.5)*.34
            ax.bar(x,np.array(vals)*100,width=.34,label='总体RMS' if j==0 else '频带能量比',color=['#2476b5','#d65d39'][j])
            for xx,val in zip(x,vals):ax.text(xx,val*100+1,f'{val*100:.1f}',ha='center',fontsize=8)
        ax.set_xticks(np.arange(3),[TITLES[s] for s in SETTINGS],rotation=10)
        ax.set(title=title,ylabel='外层折外预测 / %',ylim=(0,108))
    axes[0].legend(fontsize=8);fig.suptitle('仅阈值确定集：4折外层 × 3折内层分组交叉验证')
    fig.tight_layout();fig.savefig(OUT/'01_performance.png',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric,title in zip(axes,['balanced_accuracy','file_balanced_accuracy'],['窗口级折外平衡准确率及各折波动','文件级多数表决（平票判泄漏）']):
        for j,method in enumerate(['rms','band_ratio']):
            vals=[summary[(summary.setting==s)&(summary.method==method)][metric].iloc[0] for s in SETTINGS]
            x=np.arange(3)+(j-.5)*.18
            ax.plot(x,np.array(vals)*100,'o-',label='总体RMS' if j==0 else '频带能量比',color=['#2476b5','#d65d39'][j])
            if metric=='balanced_accuracy':
                for xx,s in zip(x,SETTINGS):
                    points=folds[(folds.setting==s)&(folds.method==method)][metric].to_numpy()*100
                    ax.scatter(np.full(4,xx),points,marker='x',alpha=.6,color=['#2476b5','#d65d39'][j])
        ax.axhline(50,color='gray',ls='--');ax.set_xticks(range(3),[TITLES[s] for s in SETTINGS]);ax.set(title=title,ylabel='平衡准确率 / %',ylim=(0,105));ax.legend(fontsize=8)
    fig.suptitle('叉号为单折结果；同一采集组的窗口和双传感器并非独立实验')
    fig.tight_layout();fig.savefig(OUT/'02_stability.png',bbox_inches='tight');plt.close(fig)
    config=dict(scope='calibration RAW only; no test signals or test results read',outer_folds=4,inner_folds=3,
                grouping='structure + leak type + flow + noise; paired H1/H2 never split',
                strata='architecture + binary label at group level',band_edges_hz=EDGES,
                candidates=len(ratio_columns),ratio_directions=[1,-1],rms_direction='>=, identical to original baseline',
                selection='maximize pooled inner OOF balanced accuracy; tie uses first predefined candidate',
                threshold='training-only maximum balanced accuracy, ties prefer larger signed threshold',
                psd='Welch 4096 samples, overlap 2048, 8000Hz; sum bins within disjoint bands',
                primary_metric='window OOF balanced accuracy; equal 30 windows per file',
                note='No final deployment model fitted. Outer results are development diagnostics, not untouched test performance.')
    (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))
    print(folds.groupby(['setting','method']).balanced_accuracy.agg(['min','max']).to_string())


if __name__=='__main__':main()
