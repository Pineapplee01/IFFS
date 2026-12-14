"""Post-hoc fifth-step tie resolution on UCI folds, keeping the RF seed fixed."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from joblib import Parallel, delayed, parallel_config
from scripts.reference_diagnosis import OUT, read
from scripts.reference_audit import FILES
from scripts.real_context import BallTree, OPTIONS, global_bins, conditional_entropy, filter_ranking


def probe(name,i,tr,te):
    X,y,_ = read(name)
    A = MinMaxScaler().fit(X[tr]).transform(X)
    yt = y[tr]
    bins = global_bins(A[tr])
    order = filter_ranking(A[tr],yt,X.shape[1],'cmim')
    prefix = order[:4]
    z = A[tr][:,prefix]
    joint = np.unique(bins[:,prefix],axis=0,return_inverse=True)[1].ravel()
    geo = BallTree(**OPTIONS).fit(z).predict(z)
    def loss(g,j):
        return conditional_entropy(yt,10*g+bins[:,j],len(np.unique(y)))
    scores = {j:loss(joint,j) for j in order[4:]}
    tied = [j for j,v in scores.items() if v<=min(scores.values())+1e-12]
    acc = {}
    for j in tied:
        B = A[:,sorted(prefix+[j])]
        rf = RandomForestClassifier(n_estimators=64,n_jobs=1,random_state=173+i,class_weight='balanced')
        pred = rf.fit(B[tr],yt).predict(B[te])
        acc[j] = f1_score(y[te],pred,average='macro',zero_division=0)
    jg = min(tied,key=lambda j:(loss(geo,j),j))
    return dict(dataset=name,fold=i,n=len(tied),first=acc[min(tied)],uniform=np.mean(list(acc.values())),
                cmim_order=acc[tied[0]],geo_order=acc[jg],cmim_id=tied[0],geo_id=jg)


if __name__=='__main__':
    jobs = []
    for name in FILES:
        X,y,_ = read(name)
        for i,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=173).split(X,y)):
            jobs.append(delayed(probe)(name,i,tr,te))
    with parallel_config(backend='loky',inner_max_num_threads=1):
        df = pd.DataFrame(Parallel(n_jobs=6)(jobs))
    check = pd.read_csv(OUT/'real_context.csv').query("method=='fixed_joint' and dataset!='edge'")
    joined = df.merge(check,on=['dataset','fold'],validate='1:1')
    assert len(joined)==20 and np.allclose(joined['first'],joined.macro_f1)
    df.to_csv(OUT/'tie_check.csv',index=False,mode='x')
    print(df.groupby('dataset').mean())
