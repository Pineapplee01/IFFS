"""Diagnostic only: same candidate bins, different conditioning partitions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel,delayed,parallel_config
from data_io import file_hash
from gbfs.balls import BallTree
from gbfs.information import conditional_entropy, filter_ranking, global_bins
from scripts.reference_diagnosis import OUT, read
from scripts.granularity_study import OPTIONS

COLS = ('http.content_length http.response tcp.connection.fin tcp.connection.rst '
        'tcp.connection.syn tcp.connection.synack tcp.flags tcp.flags.ack tcp.len '
        'mqtt.len mqtt.msgtype mqtt.proto_len mqtt.topic_len mqtt.ver').split()


def edge():
    src = next(Path('../datasets').rglob('ML-EdgeIIoT-dataset.csv'))
    d = pd.read_csv(src,dtype=str,keep_default_na=False)
    valid = d['frame.time'].str.strip().str.fullmatch(r'2021 [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]+')
    endpoints = []
    for side in ['src','dst']:
        ip = d['ip.'+side+'_host']
        port = pd.to_numeric(d['tcp.'+side+'port'],errors='coerce')
        valid &= ip.str.fullmatch(r'(?:[0-9]{1,3}\.){3}[0-9]{1,3}') & port.between(1,65535) & (port%1==0)
        endpoints.append(ip+':'+port.astype(str))
    fields = d[COLS].apply(pd.to_numeric,errors='coerce')
    valid &= fields.notna().all(axis=1) & fields.ge(0).all(axis=1)
    for col in COLS[1:6]+['tcp.flags.ack']:
        valid &= fields[col].isin([0,1])
    kept = d.loc[valid,'Attack_type']
    rng = np.random.default_rng(173)
    idx = np.sort(np.concatenate([rng.choice(a,min(1200,len(a)),replace=False)
                                for a in kept.groupby(kept).groups.values()]))
    groups = np.unique(np.sort(np.column_stack(endpoints)[idx].astype(str),axis=1),axis=0,return_inverse=True)[1].ravel()
    labels,y = np.unique(d.loc[idx,'Attack_type'],return_inverse=True)
    observed = pd.util.hash_pandas_object(fields.loc[idx],index=False).reset_index(drop=True)
    counts = pd.crosstab(observed,y)
    meta = dict(source_sha256=file_hash(src),raw=len(d),valid=len(kept),sample=len(idx),
                distinct_vectors=len(counts),empirical_accuracy_ceiling=counts.max(axis=1).sum()/len(idx),
                groups=len(np.unique(groups)),classes=labels.tolist(),fields=COLS,
                class_counts=kept.value_counts().to_dict(),sample_counts=np.bincount(y).tolist())
    print(meta,flush=True)
    return fields.loc[idx].to_numpy(float),y,groups,meta


def trial(name,i,X,y,tr,te,groups):
    np.random.seed(173+i)
    if groups is not None:
        assert not np.intersect1d(groups[tr],groups[te]).size
    assert len(np.unique(y[tr]))==len(np.unique(y))
    scale = MinMaxScaler().fit(X[tr])
    A,B = scale.transform(X[tr]),scale.transform(X[te])
    yt = y[tr]
    bins = global_bins(A)
    labels = np.unique(y)
    cmim = filter_ranking(A,yt,5,'cmim')
    cache,models,rows = {},{},[]
    def partitions(prefix):
        key = tuple(prefix)
        if key in cache:
            return cache[key]
        z = A[:,prefix]
        joint = np.unique(bins[:,prefix],axis=0,return_inverse=True)[1].ravel()
        geo = BallTree(**OPTIONS).fit(z).predict(z)
        sup = BallTree(**OPTIONS).fit(z,yt).predict(z)
        m = len(np.unique(geo))
        km = KMeans(n_clusters=m,random_state=173+i,n_init=3).fit_predict(z) if m>1 else geo
        assert len(np.unique(km))==m
        random = np.random.default_rng(173+i).permutation(geo)
        values = {}
        for tag,g in [('joint',joint),('geo',geo),('purity',sup),('km',km),('random',random)]:
            h = conditional_entropy(yt,g,len(labels))
            values[tag] = np.array([h-conditional_entropy(yt,10*g+code,len(labels))
                                    if j not in prefix else -1. for j,code in enumerate(bins.T)])
        s = np.mean(np.bincount(joint)[joint]<5)
        values['blend'] = (1-s)*values['joint']+s*values['geo']
        cache[key] = values,s,m,len(np.unique(joint))
        return cache[key]

    def score(method,cols,s,m,n):
        key = tuple(sorted(cols))
        if key not in models:
            model = RandomForestClassifier(n_estimators=64,n_jobs=1,random_state=173+i,
                        class_weight='balanced').fit(A[:,key],yt)
            models[key] = f1_score(y[te],model.predict(B[:,key]),labels=labels,
                                   average='macro',zero_division=0)
        rows.append(dict(dataset=name,fold=i,method=method,macro_f1=models[key],
                         fields='|'.join(map(str,cols)),sparse=s,balls=m,joint_groups=n,
                         train=len(tr),heldout=len(te),heldout_classes=len(np.unique(y[te]))))
    score('cmim',cmim,None,None,None)
    for fixed in [False,True]:
        for tag in ['joint','geo','purity','km','random','blend']:
            cols = cmim[:4] if fixed else cmim[:1]
            while len(cols)<5:
                values,s,m,n = partitions(cols)
                j = np.flatnonzero(values[tag]>=values[tag].max()-1e-12)[0]
                cols.append(int(j))
            score(('fixed_' if fixed else '')+tag,cols,s,m,n)
    return rows


if __name__=='__main__':
    X,y,g,meta = edge()
    jobs, audits = [], []
    vectors = pd.util.hash_pandas_object(pd.DataFrame(X),index=False)
    for name in ['edge','wine','sonar','Glass','wdbc']:
        if name=='edge':
            splits = StratifiedGroupKFold(5,shuffle=True,random_state=173).split(X,y,g)
        else:
            X,y,_ = read(name)
            g = None
            splits = StratifiedKFold(5,shuffle=True,random_state=173).split(X,y)
        for i,(tr,te) in enumerate(splits):
            if name=='edge':
                audits.append(dict(fold=i,train=len(tr),eval_rows=len(te),
                    train_groups=len(set(g[tr])),overlap=len(set(g[tr])&set(g[te])),
                    vector_match=vectors.iloc[te].isin(vectors.iloc[tr]).mean(),
                    min_class=np.bincount(y[te]).min(),max_class=np.bincount(y[te]).max()))
            jobs.append(delayed(trial)(name,i,X,y,tr,te,g))
    with parallel_config(backend='loky',inner_max_num_threads=1):
        runs = Parallel(n_jobs=6)(jobs)
    df = pd.DataFrame([r for run in runs for r in run])
    print(df.pivot_table(index='method',columns='dataset',values='macro_f1').round(4))
    print(df.query("method=='fixed_geo'").groupby('dataset')[['sparse','balls','joint_groups','heldout_classes']].mean())
    df.to_csv(OUT/'real_context.csv',index=False,mode='x')
    pd.DataFrame(audits).to_csv(OUT/'edge_folds.csv',index=False,mode='x')
    (OUT/'edge_card.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
