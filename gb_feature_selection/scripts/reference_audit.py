"""Verify label mapping against UCI archives and audit fold-level artifacts."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd
from scripts.reference_diagnosis import OUT, DATA, read
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from gbfs.information import global_bins, conditional_entropy


def ties(fixed):
    records = []
    for name in FILES:
        X,y,_ = read(name)
        for i,(tr,_) in enumerate(StratifiedKFold(5,shuffle=True,random_state=173).split(X,y)):
            fields = fixed.query("dataset==@name and fold==@i and method=='fixed_joint'").fields.item()
            cols = list(map(int,fields.split('|')))
            codes = global_bins(MinMaxScaler().fit_transform(X[tr]))
            g = np.unique(codes[:,cols[:4]],axis=0,return_inverse=True)[1].ravel()
            loss = {j: conditional_entropy(y[tr],10*g+b,len(np.unique(y)))
                    for j,b in enumerate(codes.T) if j not in cols[:4]}
            winners = [j for j,v in loss.items() if v<=min(loss.values())+1e-12]
            assert cols[-1]==min(winners)
            records.append(dict(dataset=name,fold=i,candidates=len(loss),tied_best=len(winners),
                                singleton_fraction=np.mean(np.bincount(g)[g]==1)))
    pd.DataFrame(records).to_csv(OUT/'joint_ties.csv',index=False)

FILES = {'wine':'wine.data','sonar':'sonar.all-data','wdbc':'wdbc.data','Glass':'glass.data'}


def verify_sources():
    rows = []
    for name,filename in FILES.items():
        src = Path('data/reference_uci')/(name+'.zip')
        with ZipFile(src) as archive:
            raw = pd.read_csv(archive.open(filename),header=None)
        if name in ('wdbc','Glass'):
            raw = raw.iloc[:,1:]
        if name in ('sonar','Glass'):
            raw = raw.iloc[:,[-1]+list(range(raw.shape[1]-1))]
        local = pd.read_csv(DATA/(name+'.csv'),header=None)
        def keys(frame):
            return list(map(tuple,frame.iloc[:,1:].to_numpy(float).round(8)))
        ref,obs = keys(raw),keys(local)
        assert Counter(ref)==Counter(obs)
        # Compare per-label multisets; this also works with duplicate feature rows.
        def partition(frame,features):
            return Counter(tuple(sorted(features[i] for i in ix))
                           for ix in frame.groupby(frame.columns[0]).indices.values())
        matched = partition(raw,ref)==partition(local,obs)
        rows.append(dict(name=name,rows=len(obs),same_features=True,labels_match_up_to_renaming=matched,
                         sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
    df = pd.DataFrame(rows)
    print(df.iloc[:,:4])
    df.to_csv(OUT/'source_check.csv',index=False)


def audit():
    summary = []
    for name in ['wine','sonar','wdbc','Glass_UCI']:
        for sigma in ([1.3,.5] if name in ['wine','sonar'] else [1.3]):
            df = pd.read_csv(OUT/f'{name}_{sigma}.csv')
            expected = 30 if name in ['wine','sonar'] and sigma==1.3 else 10
            assert len(df)==expected*3*9
            assert not df.duplicated(['fold','classifier','method']).any()
            wide = df.pivot(index=['fold','classifier'],columns='method',values='k')
            assert (wide.full==wide.gc_matched).all()
            for clf,sub in [('avg',df),*df.groupby('classifier')]:
                wide = sub.pivot(index=['fold','classifier'],columns='method',values='acc')
                row = dict(dataset=name,sigma=sigma,classifier=clf,
                           n_folds=expected,k=sub[sub.method=='full'].k.mean(),
                           delta=(wide.full-wide.gc_matched).mean())
                summary.append({**row,**wide.mean().to_dict()})
    pd.DataFrame(summary).to_csv(OUT/'paper_comparison.csv',index=False)
    rc = pd.read_csv(OUT/'real_context.csv')
    assert len(rc)==325 and not rc.duplicated(['fold','dataset','method']).any()
    assert rc.fields.str.split('|',regex=False).map(lambda x:len(set(x))==5).all()
    fixed = rc[rc.method.str.startswith('fixed_')]
    assert (fixed.groupby(['dataset','fold']).fields.agg(lambda a:a.str.rsplit('|',n=1).str[0].nunique())==1).all()
    assert pd.read_csv(OUT/'edge_folds.csv').overlap.eq(0).all()
    ties(fixed)
    for filename,size,missing in [('components.csv',270,0),('zoo_transfer.csv',36,1)]:
        a = pd.read_csv(OUT/filename)
        assert len(a)==size and a.acc.isna().sum()==missing
        assert not a.duplicated([k for k in ['dataset','fold','method','classifier'] if k in a]).any()
    rc.pivot_table(index='method',columns='dataset',values='macro_f1').to_csv(OUT/'context_mean.csv')


if __name__=='__main__':
    verify_sources()
    audit()
