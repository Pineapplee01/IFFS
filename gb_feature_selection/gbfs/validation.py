"""Preprocessing and two-way training-fold review, shared across methods."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from .information import discretize, mi


def prepare(train,test):
    if np.isnan(train).all(axis=0).any():
        raise ValueError("A field is entirely missing in a training partition")
    med=np.nanmedian(train,axis=0)
    def clean(x):
        return np.log1p(np.where(np.isnan(x),med,x))
    scaler=StandardScaler()
    return scaler.fit_transform(clean(train)),scaler.transform(clean(test))


def evaluate(cm):
    n=cm.sum(1)
    tp=cm.diagonal()
    recall=tp/np.maximum(n,1)
    return dict(macro_f1=(2*tp/np.maximum(n+cm.sum(0),1)).mean(),balanced_accuracy=recall.mean(),accuracy=tp.sum()/n.sum())


class Review:
    def __init__(self,raw,y,groups,seed):
        self.seed=seed
        self.y=y
        self.inner=[]
        assert len(np.unique(groups))==2
        for group in np.unique(groups):
            tr=groups!=group
            x,v=prepare(raw[tr],raw[~tr])
            assert set(y[tr])==set(y[~tr])==set(range(y.max()+1))
            self.inner.append((x,y[tr],v,y[~tr]))
        self.x,_=prepare(raw,raw[:1])
        self.z=discretize(self.x)
        self.base=np.array([mi(a,y) for a in self.z.T])
        self.first=int(self.base.argmax())
        self.cache={}

    def validate(self,cols):
        key=tuple(sorted(cols))
        if key not in self.cache:
            results=[]
            for x,y,v,t in self.inner:
                a=x[:,list(key)]
                h=v[:,list(key)]
                for clf in [ExtraTreesClassifier(n_estimators=24,min_samples_leaf=3,class_weight='balanced',n_jobs=1,random_state=self.seed),
                            LogisticRegression(max_iter=1500,class_weight='balanced',random_state=self.seed)]:
                    pred=clf.fit(a,y).predict(h)
                    if hasattr(clf, 'n_iter_') and clf.n_iter_.max() >= clf.max_iter:
                        raise RuntimeError('LR did not converge')
                    c=y.max()+1
                    cm=np.bincount(t*c+pred,minlength=c*c).reshape(c,c)
                    results.append(float(evaluate(cm)['macro_f1']))
            self.cache[key]=results
        return self.cache[key]
