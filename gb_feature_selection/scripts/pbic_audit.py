"""Export aggregates only. Recompute anchor overlaps on common held-out records."""
from scripts.pbic_select import *
from itertools import combinations
import zipfile,hashlib
def pack(x):return int.from_bytes(np.packbits(x).tobytes(),'little')
def mask(x,ix):
    arr=np.zeros_like(x)
    arr[x]=ix
    return pack(arr)

def audit(src,dest):
    tasks=read(dest/'complete.json')['tasks']
    assert read(src/'complete.json')['tasks']==tasks
    lock=read(dest/'lock.json')
    assert len(lock)==tasks*2 and all(file_hash(src/p)==h for p,h in lock.items())
    rows=[];pairs=[];seen=set()
    for ds in ['X','Edge']:
        for k in ([5,8] if tasks==60 else [2,3,5,8,12]):
            folds=[]
            for s in SEEDS:
                total=0;covered=0
                for f in (1,2,3):
                    stem=f'{ds}_{s}_{f}_{k}'
                    r=read(dest/(stem+'.json'));sel=read(src/(stem+'.json'))
                    path=BASE/ds/f'{s}_{f}.npy'
                    assert file_hash(path)==r['sha']==sel['sha']
                    test=np.load(path)==2
                    te=pack(test)
                    assert not covered&te
                    total+=te.bit_count();covered|=te
                    assert test.sum()==r['test']
                    assert set(r['rows'])==set(sel['methods'])
                    masks={}
                    changes=set()
                    with np.load(src/(stem+'.npz')) as routes:
                        for name,v in r['rows'].items():
                            it=sel['methods'][name]
                            assert it['field']==v['field'] and sum(it['support'])==r['train']
                            assert abs(sum(it['bits'])-v['bits'])<1e-8
                            assert len(v['reps']) in (0,5)
                            if v['changed']:
                                assert len(v['reps'])==5 and 32<=v['changed']<=5000
                                changes.add(v['changed'])
                            assert 0<=v['f1']<=1 and 0<=v['far']<=1
                            route=routes[name]
                            assert len(route)==r['test'] and route.max()<it['m']
                            assert np.count_nonzero(route==it['top'])==v['held_n']
                            if k in (5,8) and v['eligible']:
                                bits=np.array(it['bits'])
                                ix=np.argsort(-bits,kind='stable')
                                keep=ix[:np.searchsorted(bits[ix].cumsum(),.8*bits.sum())+1]
                                masks[name]=(mask(test,route==it['top']),mask(test,np.isin(route,keep)))
                            if name in ('Tip','G1-Tip','Dual-Tip'):
                                base={'Tip':'P1','G1-Tip':'G1','Dual-Tip':'Dual'}[name]
                                prior=routes[base]
                                link=np.zeros(sel['methods'][base]['m'],int)
                                link[prior]=route
                                assert np.array_equal(link[prior],route) and it['m']<=len(link)
                            rows.append(dict(ds=ds,k=k,seed=s,fold=f,method=name,sha=r['sha'],train=r['train'],
                                test=r['test'],prefix=r['prefix'],proposals=sel.get('proposals',{}),**v))
                    assert len(changes)<=1
                    folds.append((te,masks,r))
                    seen.add(stem)
                assert total==covered.bit_count()==SOURCES[ds][1]
            if k not in (5,8):continue
            for (a,x,p),(b,y,q) in combinations(folds,2):
                if p['seed']==q['seed']:continue
                common=a&b
                for m in sorted(x.keys()&y.keys()):
                    def overlap(i):
                        u=(x[m][i]|y[m][i])&common
                        return (x[m][i]&y[m][i]).bit_count()/u.bit_count() if u else None
                    pairs.append(dict(ds=ds,k=k,method=m,s=p['seed'],f=p['fold'],t=q['seed'],h=q['fold'],
                        anchors=common.bit_count(),same_prefix=p['prefix']==q['prefix'],
                        same_field=p['rows'][m]['field']==q['rows'][m]['field'],top=overlap(0),mass80=overlap(1)))
    assert len(seen)==tasks
    return dict(rows=rows,anchors=pairs,tasks=tasks,source=str(src),evaluation=str(dest))
if __name__=='__main__':
    for label,start in [('main',1),('dual',3)]:
        obj=audit(Path(sys.argv[start]),Path(sys.argv[start+1]))
        save(OUT/(label+'.json'),obj)
        print(label,len(obj['rows']),len(obj['anchors']))
    with zipfile.ZipFile(OUT/'verified.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name in ['main.json','dual.json']:z.write(OUT/name,name)
    print(file_hash(OUT/'verified.zip'))