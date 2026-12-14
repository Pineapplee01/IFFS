"""Component-only checks. Read pinned upstream definitions; skip notebook entry points."""
import hashlib
import json
import subprocess
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits
from scripts.reference_diagnosis import REFS, OUT, read, joint_rank

sys.path.insert(0,str(REFS/'FGFSD'))
import fgfsd


def gbdh_defs():
    archive = REFS/'GBDH-FS'/'GBDH-FS.rar'
    raw = subprocess.check_output(['tar','-xOf',str(archive),'GBDH-FS/code/GBDH-FS.ipynb'])
    cell = ''.join(json.loads(raw)['cells'][0]['source'])
    if hashlib.sha256(cell.encode()).hexdigest()!='dc03fd531e608a31aef7f8fe4e1fcdbe3cad591d7c05be48e77b24072769be45':
        raise ValueError('Review updated upstream notebook first')
    code = cell.split('def train_and_evaluate')[0].replace('from matplotlib import pyplot as plt','')
    ns = {}
    with warnings.catch_warnings():
        exec(compile(code,'GBDH-FS.ipynb','exec'),ns)
    return ns


def hypergraph(ns,A,y):
    data = np.column_stack([A,y])
    attrs = ns['global_attr_index'] = ns['re_attr'](data)
    balls = ns['GBList'](np.column_stack([data,np.arange(len(A))]),list(range(A.shape[1])),attrs)
    balls.init_granular_balls(purity=1,min_sample=10)
    labels = np.array([ball.label for ball in balls.granular_balls])
    diff = ns['Faia_vectorized'](balls.get_center(),attrs,.5)
    cut = ns['lamadax_fun'](diff,ns['Fai'](diff),labels)
    weights,_ = ns['w_e'](diff,cut,labels,np.array(balls.get_data_size()))
    selected,_ = ns['reduct2'](weights,data.shape[1])
    return list(selected) if len(selected) else list(range(A.shape[1]))


def run():
    ns = gbdh_defs()
    fgfsd.VERBOSE = 0
    rows = []
    for name in ['wine','Glass','wdbc']:
        X,y,_ = read(name)
        for fold,(tr,te) in enumerate(StratifiedKFold(10,shuffle=True,random_state=173).split(X,y)):
            seed = 173+fold
            np.random.seed(seed)
            scale = MinMaxScaler().fit(X[tr])
            A,B,yt = scale.transform(X[tr]),scale.transform(X[te]),y[tr]
            if name=='wine':
                noisy,mask,_ = fgfsd.inject_noise_and_fuzzify(yt.astype(float),.1,.1,seed)
                A,yt = A[~mask],noisy[~mask].astype(int)
                chosen = fgfsd.select_features_fgfsd(A,yt,mask,.5,30,seed)
                models = {'SVM':make_pipeline(StandardScaler(),SVC(C=5))}
                tag = 'fgfsd_no_dqn'
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',UserWarning)
                    chosen = hypergraph(ns,A,yt)
                models = dict(KNN=KNeighborsClassifier(5),NB=GaussianNB(),
                              CART=DecisionTreeClassifier(random_state=seed),SVM=SVC())
                tag = 'gbdh'
            assert chosen and len(set(chosen))==len(chosen)
            for method,cols in [(tag,chosen),('all',list(range(A.shape[1]))),
                                ('joint_matched',joint_rank(A,yt,len(chosen)))]:
                for clf,m in models.items():
                    ids = sorted(cols)
                    acc = m.fit(A[:,ids],yt).score(B[:,ids],y[te])
                    rows.append(dict(dataset=name,fold=fold,method=method,classifier=clf,
                                  fields='|'.join(map(str,ids)),k=len(ids),acc=acc))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'components.csv',index=False,mode='x')
    print(df.groupby(['dataset','method'])[['acc','k']].mean())


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
