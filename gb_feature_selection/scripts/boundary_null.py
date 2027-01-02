"""Fixed four-field geometry falsification. Training labels only, no RF/test pass."""
from multiprocessing import get_context
from scripts.boundary_run import Path,read,save,cohort,encode,np,SEEDS,os
from gbfs.holdout.boundary import BallTree,OPTIONS,incremental,describe,graph,contrast,index_edges,halves
import sys
out=Path(os.environ['IFFS_OUT'])
src=Path(sys.argv[1])
def work(job):
    s,t=job
    q,names,yt,groups=records[s]
    if t=='B':yt=(yt>0).astype(int)
    a=read(src/f'{d}_{s}_{t}_Full.json')
    assert a['split']==meta['splits'][str(s)]['sha256'] and names==a['names']
    c=int(yt.max()+1)
    code=halves(groups,71000+s)*c+yt
    for k,j in enumerate(a['cols'][:4],1):
        x=np.ascontiguousarray(q[a['cols'][:k]].T,dtype=float)
        x/=np.maximum(1,x.max(0))
        if k==1:g=BallTree(**dict(OPTIONS,purity_mode='bic')).fit(x,yt).predict(x)
        else:g,_=incremental(x,g,yt,h)
        h,mu,r=describe(x,g,yt)
        assert len(h)==a['steps'][k-1]['balls']
    step=a['steps'][4]
    seed=s+7103*5
    orig,_=graph(h,mu,r,seed,'Full')
    assert np.allclose(orig,step['edges'])
    label=h.argmax(1)
    choices=[('Full',orig),('NoRadius',graph(h,mu,r,seed,'NoRadius')[0])]
    for rep in range(20):
        choices.append(('Shuffle',graph(h,mu,r,seed+rep,'Shuffle')[0]))
        rng=np.random.default_rng(92000+s+rep)
        edges=[(i,ci,int(rng.choice(np.flatnonzero(label==cj))),cj,w) for i,ci,j,cj,w in orig]
        choices.append(('RandomTarget',edges))
    links=[index_edges(e) for _,e in choices]
    best=np.zeros(len(links))
    field=['']*len(links)
    for j,col in enumerate(q):
        if j in a['cols'][:4]:continue
        b=int(col.max())+1
        hist=np.bincount((g*b+col)*(2*c)+code,minlength=len(h)*b*2*c).reshape(len(h),b,2,c)
        l,e,r0,val=step['scores'][names[j]]
        scores=l+step['peak']*(.35*np.array([contrast(hist,edges) for edges in links])+.20*r0)
        assert abs(scores[0]-val)<1e-9
        for i in np.flatnonzero(scores>best+1e-12):
            best[i]=scores[i];field[i]=names[j]
    assert field[0]==step['field']
    rows=[dict(dataset=d,task=t,seed=s,mode=m,rep=(i-2)//2 if i>1 else 0,actual=field[0],selected=field[i],
           changed=int(field[0]!=field[i]),edges=len(orig),replaced=sum(x[2]!=y[2] for x,y in zip(orig,e)))
           for i,(m,e) in enumerate(choices)]
    save(out/f'{d}_{s}_{t}.json',rows)
    return job
if __name__=='__main__':
    for d in ('X','Edge'):
        meta,x,y,groups,splits=cohort(d)
        records={}
        for s in SEEDS:
            tr=np.flatnonzero(splits[s]==0)
            _,q,names,_=encode(x,tr,meta['names'])
            records[s]=(np.ascontiguousarray(q),names,y[tr],groups[tr])
        with get_context('fork').Pool(4,maxtasksperchild=1) as pool:
            print(d,pool.map(work,[(s,t) for s in SEEDS for t in 'BM']),flush=True)
        save(out/(d+'.done'),True)
        records.clear()
