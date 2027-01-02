"""Check the change in correct predictions within training-defined regions, Edge k=8."""
from scripts.pbic_select import *
from scripts.e123_regions import RandomForestClassifier,matrix,metrics

def one(task):
    ds,s,f,k=task
    src,sha,tr,te,y,z,q,qt,names,ix=parts(*task)
    stem='_'.join(map(str,task))
    data=read(Path(sys.argv[1])/(stem+'.json'))
    ev=read(Path(sys.argv[2])/(stem+'.json'))
    assert sha==data['sha']==ev['sha']
    raw=read(BASE/ds/'registry.json')
    truth=y[te].astype(int);c=len(raw['labels'])
    def predict(cols):
        cols=sorted(cols)
        tag='-'.join(str(raw['names'].index(names[j])) for j in cols)
        x=z[cols].T.copy()
        clf=RandomForestClassifier(n_estimators=64,n_jobs=1,random_state=s,class_weight='balanced').fit(x[tr],y[tr])
        pred=clf.predict(x[te])
        cm=matrix(truth,pred,c)
        cache=src/'eval'/(tag+'.json')
        if cache.exists():assert np.array_equal(cm,read(cache)['cm'])
        return pred,metrics(cm)[0]
    prior,f0=predict(ix)
    predictions={}
    out=[]
    with np.load(Path(sys.argv[1])/(stem+'.npz')) as a:
        for name in ['P1','G1','Tip','G1-Tip']:
            v=a[name]
            r=data['methods'][name]
            j=r['j']
            if j not in predictions:predictions[j]=predict(ix+[j])
            pred,f1=predictions[j]
            assert abs(f1-ev['rows'][name]['f1'])<1e-10
            top=v==r['top']
            assert top.sum()==ev['rows'][name]['held_n']
            hit=(prior!=truth)&(pred==truth)
            harm=(prior==truth)&(pred!=truth)
            for label,mask in [('top',top),('other',~top)]:
                out.append(dict(seed=s,fold=f,method=name,field=names[j],area=label,n=int(mask.sum()),
                    fixed=int((mask&hit).sum()),broken=int((mask&harm).sum()),
                    before=f0,after=f1,delta=100*(f1-f0),
                    fixed_class=np.bincount(truth[mask&hit],minlength=c).tolist(),
                    broken_class=np.bincount(truth[mask&harm],minlength=c).tolist()))
    save(OUT/(stem+'.json'),out)
    return task
if __name__=='__main__':
    tasks=[('Edge',s,f,8) for s in SEEDS for f in (1,2,3)]
    run(one,tasks,6)
    rows=[r for file in sorted(OUT.glob('Edge*.json')) for r in read(file)]
    assert len(rows)==120
    save(OUT/'region.json',dict(labels=read(BASE/'Edge'/'registry.json')['labels'],rows=rows))
    print(file_hash(OUT/'region.json'))