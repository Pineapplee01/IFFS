"""Exploratory generator. Compare two legal Lloyd solutions with train-group evidence."""
from scripts.pbic_select import *
from scripts.g1_balls import alternate
from gbfs.balls import bic_improvement

def loss(hist):
    return -(hist*np.log2((hist[::-1]+.5)/(hist[::-1].sum(1,keepdims=True)+.5*hist.shape[1]))).sum(1)

class DualTree(BallTree):
    def fit_grouped(self,x,y,half):
        self.nodes=[];self.n_leaves=0
        self.stops=dict(size=0,depth=0,bic=0,no_split=0,pure=0)
        self.counts=dict(compete=0,replace=0,rescue=0)
        c=int(y.max()+1)
        def grow(ix,depth):
            pos=len(self.nodes); self.nodes.append(None)
            def leaf(reason):
                self.nodes[pos]=self.n_leaves;self.n_leaves+=1;self.stops[reason]+=1
                return pos
            if len(ix)<2*self.min_leaf:return leaf('size')
            if depth==self.max_depth:return leaf('depth')
            yy=y[ix]
            if yy.min()==yy.max():return leaf('pure')
            v=x[ix]
            codes=half[ix]*c+yy
            parent=np.bincount(codes,minlength=2*c).reshape(2,c)
            def merit(ab):
                if ab is None:return None
                side=self.partition(v,*ab).astype(bool)
                if min(side.sum(),len(ix)-side.sum())<self.min_leaf:return None
                net=bic_improvement(yy,side)
                if net<=0:return (float('-inf'),side,ab,net)
                right=np.bincount(codes[side],minlength=2*c).reshape(2,c)
                left=parent-right
                worst=(loss(parent)-loss(left)-loss(right)).min()
                if min(right.sum(1).min(),left.sum(1).min())<8:worst=-np.inf
                return worst,side,ab,net
            first=merit(self._centres(v))
            if first is None:first=merit(alternate(self,v)[0])
            axis=int(v.var(0).argmax())
            vals,cnt=np.unique(v[:,axis],return_counts=True)
            second=None
            if len(vals)>1:
                n=cnt.cumsum()[:-1]
                cut=int(np.minimum(n,len(ix)-n).argmax())
                side=v[:,axis]>vals[cut]
                if min(side.sum(),len(ix)-side.sum())>=self.min_leaf:
                    for _ in range(self.max_iter):
                        a,b=v[~side].mean(0),v[side].mean(0)
                        nxt=self.partition(v,a,b).astype(bool)
                        if np.array_equal(nxt,side) or not nxt.any() or nxt.all():break
                        side=nxt
                    second=merit((a,b))
            best=first
            if second and second[0]>0:
                self.counts['compete']+=1
                if first is None or second[0]>max(0,first[0])+1e-8:
                    self.counts['replace']+=1
                    self.counts['rescue']+=int(first is None or first[3]<=0)
                    best=second
            if best is None:return leaf('no_split')
            if best[3]<=0:return leaf('bic')
            _,side,(a,b),_=best
            left=grow(ix[~side],depth+1);right=grow(ix[side],depth+1)
            self.nodes[pos]=(a,b,left,right)
            return pos
        grow(np.arange(len(y)),0)
        return self

def job(task):
    ds,s,f,k=task
    src,sha,tr,te,y,z,q,qt,names,ix=parts(*task)
    stem='_'.join(map(str,task))
    orig=Path(sys.argv[1])
    data=read(orig/(stem+'.json'))
    assert data['sha']==sha
    ids,rev=np.unique(np.load(BASE/ds/'groups.npy',mmap_mode='r')[tr],return_inverse=True)
    half=(np.random.default_rng(71000+s+f).permutation(len(ids))%2)[rev.ravel()]
    h=ctypes.CDLL(str((BASE/'counts.so').resolve()));h.gains.restype=None
    yt=y[tr].astype(int)
    a=np.ascontiguousarray(q[ix].T,dtype=float)
    scale=np.maximum(1.,a.max(0));a/=scale
    b=np.ascontiguousarray(qt[ix].T,dtype=float)/scale
    tree=DualTree(**dict(OPTIONS,purity_mode='bic')).fit_grouped(a,yt,half)
    g,v=tree.predict(a),tree.predict(b)
    mapping,events=prune(tree,g,yt,half,terminal=True)
    data['events']={'Dual':events};data['proposals']=tree.counts
    data['methods']={'P1':data['methods']['P1']}
    routes={'P1':np.load(orig/(stem+'.npz'))['P1']}
    for method,t,u in [('Dual',g,v),('Dual-Tip',mapping[g],mapping[v])]:
        vals=score(q,yt,t,[None],ix,h)
        best=float(vals.max())
        ties=np.flatnonzero(vals>=best-1e-10);j=int(ties[0]);m=int(t.max()+1)
        bits=contribution(t,yt,np.zeros(len(t),int),q[j],m)
        size=np.bincount(t);peak=int(bits.argmax())
        assert size.min()>=32 and abs(bits.sum()-best)<1e-8
        data['methods'][method]=dict(j=j,field=names[j],score=best,ties=len(ties),m=m,top=peak,
            support=size.tolist(),bits=bits.tolist(),stops=tree.stops,
            positive=int((bits>1e-10).sum()),share=bits[peak]/best if best>1e-10 else None)
        routes[method]=u.astype(np.int32)
    np.savez(OUT/(stem+'.npz'),**routes)
    save(OUT/(stem+'.json'),data)
    return task
if __name__=='__main__':
    tasks=[(d,s,f,k) for k in (5,8) for s in SEEDS for f in (1,2,3) for d in ('X','Edge')]
    if sys.argv[2]=='select':
        run(job,tasks,8)
    else:
        import scripts.pbic_evaluate as ev
        ev.METHODS=ev.CORE=('P1','Dual','Dual-Tip')
        assert read(ev.SRC/'complete.json')['tasks']==60
        files=sorted(list(ev.SRC.glob('[EX]*.json'))+list(ev.SRC.glob('*.npz')))
        assert len(files)==120
        save(OUT/'lock.json',{p.name:file_hash(p) for p in files})
        run(ev.evaluate,tasks,12)
    save(OUT/'complete.json',dict(tasks=len(tasks),src=sys.argv[1]))