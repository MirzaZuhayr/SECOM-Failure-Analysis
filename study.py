# %% 1. Load the original files in matching row order. A positive label means failure.
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix
import joblib, shutil
out=Path('results'); out.mkdir(exist_ok=True)
raw=Path('data/secom.zip'); raw.parent.mkdir(exist_ok=True)
if not raw.exists():
    urlretrieve('https://archive.ics.uci.edu/static/public/179/secom.zip',raw)
with ZipFile(raw) as z:
    X=pd.read_csv(z.open('secom.data'),sep=r'\s+',header=None)
    labels=pd.read_csv(z.open('secom_labels.data'),sep=' ',header=None)
assert X.shape==(1567,590) and len(labels)==len(X) and set(labels[0])=={-1,1}
X.columns=[f'S{i:03}' for i in range(1,591)]
t=pd.to_datetime(labels[1],format='%d/%m/%Y %H:%M:%S')
y=(labels[0]==1).astype(int)
print(X.shape,'failures:',y.sum(),'missing cells:',X.isna().sum().sum())
# %% 2. Use approximately 60/20/20 by time. Keep identical timestamps together. Never use time as a predictor.
order=t.sort_values(kind='stable').index
a,b=t.loc[order[int(.6*len(t))]],t.loc[order[int(.8*len(t))]]
tr,va,te=[order[m.loc[order]] for m in (t<a,(t>=a)&(t<b),t>=b)]
assert t[tr].max()<t[va].min() and t[va].max()<t[te].min()
splits=[]
for name,i in zip(['Train','Validation','Test'],[tr,va,te]):
    splits.append(dict(split=name,start=t[i].min(),end=t[i].max(),n=len(i),fail=y[i].sum(),missing=X.loc[i].isna().mean().mean()))
def save(rows,name):
    frame=pd.DataFrame(rows); frame.to_csv(out/(name+'.csv'),index=False); return frame
print(save(splits,'splits').to_string(index=False))
# %% 3. Fit on training rows only. Compare a simple linear score and a nonlinear forest, both balanced for fairness. Repeat each with the 40 highest training ANOVA F scores. The count is fixed in advance. Correlated sensors can remain.
models={}
for kind in ['Logistic','Forest']:
    for size in ['all','40']:
        clf=(LogisticRegression(C=.1,class_weight='balanced',max_iter=3000) if kind=='Logistic'
             else RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1))
        steps=[SimpleImputer(strategy='median',keep_empty_features=True),VarianceThreshold()]
        if size=='40': steps.append(SelectKBest(f_classif,k=40))
        if kind=='Logistic': steps.append(StandardScaler())
        model=make_pipeline(*steps,clf).fit(X.loc[tr],y[tr])
        key=kind+' '+size; models[key]=model
        cols=model[:-1].get_feature_names_out()
        print(key,len(cols),'inputs')
        (out/(key.replace(' ','_')+'.txt')).write_text('\n'.join(cols))
# %% 4. Set thresholds using validation only. Flag when score >= threshold. Maximize recall subject to the budget, then minimize false alarms, then take the highest threshold. Include flagging nobody. These are experimental budgets, not fab specifications.
budgets=[.05,.10,.20]
def rates(actual,s,cut):
    tn,fp,fn,tp=confusion_matrix(actual,s>=cut,labels=[0,1]).ravel()
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,recall=tp/(tp+fn) if tp+fn else np.nan,
                fpr=fp/(tn+fp) if tn+fp else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan)
policies=[]
for key,m in models.items():
    s=m.predict_proba(X.loc[va])[:,1]
    candidates=[dict(cut=c,**rates(y[va],s,c)) for c in np.r_[1.000001,np.unique(s)]]
    for budget in budgets:
        best=max((q for q in candidates if q['fpr']<=budget),key=lambda q:(q['recall'],-q['fpr'],q['cut']))
        policies.append(dict(model=key,budget=budget,cut=best['cut'],val_recall=best['recall'],val_fpr=best['fpr']))
policy=save(policies,'validation')
print(policy.round(4).to_string(index=False))
# %% 5. Evaluate frozen policies on later records. The flag-none reference has zero recall and false alarms. A random flagger independent of labels has expected recall equal to its false-alarm rate. Neither represents a known factory rule.
scores={k:m.predict_proba(X.loc[te])[:,1] for k,m in models.items()}
rows=[]; impacts=[]
for p in policies:
    r=rates(y[te],scores[p['model']],p['cut'])
    rows.append(dict(**p,**r,met=r['fpr']<=p['budget']))
    for prev in [.02,y[te].mean(),.10]:
        impacts.append(dict(model=p['model'],budget=p['budget'],prevalence=prev,
            missed=1000*prev*(1-r['recall']),unnecessary=1000*(1-prev)*r['fpr']))
res=save(rows,'test'); save(impacts,'impact_per_1000')
print(res[['model','budget','tp','fp','fn','tn','recall','fpr','precision','met']].round(4).to_string(index=False))
save(dict(original_row=te+1,time=t[te],failure=y[te],**scores),'predictions')
# %% 6. Separate ranking quality from the frozen decisions. Average precision (AP) summarizes the full ranking. The horizontal reference is the test failure fraction.
colors=['#35578c','#689fc6','#ae4b25','#008274']
def finish(name):
    plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight'); plt.show(); plt.close()
fig,ax=plt.subplots(figsize=(8,4.6)); aps=[]
for (k,s),c in zip(scores.items(),colors):
    precision,recall,_=precision_recall_curve(y[te],s)
    ap=average_precision_score(y[te],s); aps.append(dict(model=k,AP=ap))
    ax.step(recall,precision,where='post',color=c,label=f'{k}: AP {ap:.3f}')
ax.axhline(y[te].mean(),ls='--',color='gray',label=f'Failure fraction {y[te].mean():.3f}')
ax.set(xlabel='Failure recall',ylabel='Precision',title='Ranking quality on the final 314 records',ylim=(0,1.05)); ax.legend()
print(save(aps,'average_precision')); finish('precision_recall')
fig,axes=plt.subplots(1,2,figsize=(10,4.3))
for (k,g),c in zip(res.groupby('model',sort=False),colors):
    for ax,col in zip(axes,['fpr','recall']):
        ax.plot(100*g.budget,100*g[col],marker='o',color=c,label=k)
for ax,title in zip(axes,['Passing records flagged (%)','Failures caught (%)']):
    ax.set(xlabel='Validation budget (%)',ylabel=title,xticks=[5,10,20],ylim=(-1,30)); ax.grid(alpha=.18)
axes[0].plot([5,20],[5,20],'k--',label='Budget limit')
axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
finish('budgets')
# %% 7. Inspect the 10% policy over time and under additional missingness. Keep thresholds fixed. Random masking is a stress test, not a physical sensor outage. Repeats measure mask variability only.
temporal=[]; stress=[]
for p in policies:
    if p['budget']!=.10: continue
    k=p['model']; m=models[k]; cut=p['cut']
    for name,i in [('Validation',va),('Early test',te[:157]),('Late test',te[157:])]:
        temporal.append(dict(model=k,period=name,**rates(y[i],m.predict_proba(X.loc[i])[:,1],cut)))
    for frac in [0,.10,.30]:
        for seed in range(10 if frac else 1):
            masked=X.loc[te].mask(np.random.default_rng(seed).random((len(te),X.shape[1]))<frac)
            stress.append(dict(model=k,masked=frac,seed=seed,**rates(y[te],m.predict_proba(masked)[:,1],cut)))
print(save(temporal,'time').round(3).to_string(index=False))
print(save(stress,'masking').groupby(['model','masked'])[['recall','fpr']].mean().round(3))
g=res[res.model=='Forest 40']
fig,ax=plt.subplots(figsize=(7.6,4.3)); pos=np.arange(3)
for offset,col,label,c in [(-.18,'val_fpr','Validation','#35578c'),(.18,'fpr','Later test','#008274')]:
    bars=ax.bar(pos+offset,100*g[col],.34,label=label,color=c); ax.bar_label(bars,fmt='%.1f%%',padding=3)
ax.set(xticks=pos,xticklabels=['5% target','10% target','20% target'],ylabel='Passing records flagged (%)',ylim=(0,23),title='The 40-input forest exceeded two of three targets on later data')
ax.legend(frameon=False,ncol=2); finish('transfer')
# %% 8. Save the exact training pipelines and demo examples. Load only your own trusted joblib files. Each example retains all raw columns so either model can be replayed.
joblib.dump(models,'models.joblib',compress=3)
X.loc[te].to_csv(out/'examples.csv',index=False)
print('Saved models and results. The inspection score is not a calibrated probability.')
