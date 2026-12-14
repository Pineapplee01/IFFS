"""Exercise the upstream GBCFS-GBNRS class-arrival path inside training folds."""
import sys
import random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from scripts.reference_diagnosis import REFS,OUT
sys.path.insert(0,str(REFS/'CFS'))
import GBNRS
import open_learning_gbnrs as stream
from process_data import ProcessData


def main():
    raw = pd.read_csv(REFS/'CFS/data/zoo.csv',header=None).to_numpy()
    X,y = raw[:,:-1],raw[:,-1]
    rows = []
    for i,(tr,te) in enumerate(RepeatedStratifiedKFold(n_splits=3,n_repeats=3,random_state=173).split(X,y)):
        random.seed(173+i)
        np.random.seed(173+i)
        scaler = MinMaxScaler().fit(X[tr])
        A,B = scaler.transform(X[tr]),scaler.transform(X[te])
        yt = y[tr,None]
        process = ProcessData(A,yt,np.column_stack([A,yt]),.6,.4)
        init,lab,classes = process.initial_class()
        batches,_,_ = process.new_class()
        assert len(batches)==1
        chosen,remaining,gb = GBNRS.get_attribute_reduction(init,lab)
        initial = list(chosen)
        incoming = batches[0]
        unknown,_ = stream.ClassIdentification(gb,incoming,classes).class_identification(list(range(A.shape[1])))
        new,points,pseudo = stream.BallUpdate(unknown).new_balls('dbscan',0)
        merged = stream.BallUpdate(unknown).knowledge_update(gb,new)
        data,label = stream.data_merge(init,points,lab,pseudo)
        if remaining:
            chosen,_ = stream.SelectFeature(chosen,remaining,merged).select_fea(data,label)
        try:
            static,_,_ = GBNRS.get_attribute_reduction(A,yt)
        except ValueError as exc:
            if 'at least one array' not in str(exc):
                raise
            static = []
        for tag,idx in [('initial',initial),('transfer',chosen),('static',static),('all',list(range(A.shape[1])))]:
            ids = sorted(idx)
            if not ids:
                rows.append(dict(fold=i,method=tag,k=0,acc=np.nan,fields='empty upstream reduction'))
                continue
            model = KNeighborsClassifier(5).fit(A[:,ids],y[tr])
            rows.append(dict(fold=i,method=tag,k=len(ids),acc=model.score(B[:,ids],y[te]),
                       fields='|'.join(map(str,ids)),incoming=len(incoming),unknown=len(unknown),
                       pseudo_classes=len(np.unique(pseudo))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'zoo_transfer.csv',mode='x',index=False)
    print(df.groupby('method')[['k','acc','pseudo_classes']].mean())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
