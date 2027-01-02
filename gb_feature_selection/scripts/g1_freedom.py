"""Post hoc, fitting data only. Audit the degrees of freedom left in G1's tried starts.

No new trial trees, downstream models, feature choices or validation scores are produced.
"""
from pathlib import Path
import argparse
import numpy as np

from gbfs.balls import bic_improvement
from scripts.g1_balls import axis_seeds, smaller, SSE_TOL
from scripts.g1_generation import read, sha, save, c, make_trees, OPTIONS, ProposalTree
from scripts.g1_limitcheck import conditional
from scripts.g1_limits import bound
from scripts.p1_support import ids


def replay_node(tree, x, y, event):
    """Replay every start independently of the SSE winner. Deduplicate unordered splits."""
    parts = {}
    starts = valid = 0
    options = []
    for j, a, b in axis_seeds(x, tree.min_leaf):
        starts += 1
        for _ in range(tree.max_iter):
            z = tree.partition(x, a, b).astype(bool)
            if not z.any() or z.all():
                break
            left, right = x[~z].mean(axis=0), x[z].mean(axis=0)
            stable = np.allclose(a, left) and np.allclose(b, right)
            a, b = left, right
            if stable:
                break
        z = tree.partition(x, a, b).astype(bool)
        size = smaller(z)
        if size < tree.min_leaf:
            continue
        valid += 1
        key = np.packbits(z ^ z[0]).tobytes()
        cost = sum(np.sum((u-u.mean(axis=0))**2) for u in (x[~z], x[z])) / len(z)
        gain = bic_improvement(y,z)
        # Direct class-count entropy check of the unselected proposals.
        bits = len(y)*(conditional(y.tolist(), [0]*len(y)) - conditional(y.tolist(), z.tolist()))
        check = bits - .5*(len(np.unique(y))-1)*np.log2(len(y))
        assert abs(gain-check) < 1e-8 and (gain>0) == (check>0)
        if key in parts:
            assert abs(gain-parts[key]) < 1e-8
        parts[key] = gain
        options.append((cost, -size, j, z, key))
    assert starts == event['starts'] and valid == event['valid']
    positive = sum(int(v > 0) for v in parts.values())
    chosen = None
    if valid:
        best = min(v[0] for v in options)
        cost, neg, j, chosen, key = min((v for v in options if v[0]<=best+SSE_TOL), key=lambda v:v[1:3])
        assert (j, -neg) == (event['chosen_axis'],event['new_small'])
        assert abs(cost-event['mse']) < 1e-12
        assert (parts[key]>0) == (event['state']=='accepted')
    else:
        assert event['state'] not in ('accepted','rejected')
    # Under the specified rerank-only rule an already accepted proposal cannot be discarded
    # unless there is another positive partition to replace it.
    freedom = positive - int(event['state']=='accepted')
    assert freedom >= 0
    return dict(starts=starts, valid=valid, distinct=len(parts), positive=positive, alternatives=freedom), chosen


def audit(x, y, z, info, stem):
    tree = ProposalTree(**OPTIONS).fit(x,y)
    assert np.array_equal(z, tree.predict(x))
    events = {d['path']:d for d in info['events']}
    rows = []
    # In the optimistic relaxation an entire affected subtree can be freely repartitioned.
    merged = z.copy()
    free = np.zeros(len(z), dtype=bool)
    stack = [(0,'r',np.arange(len(y)))]
    while stack:
        index, path, ix = stack.pop()
        v = tree.nodes[index]
        end = isinstance(v,int)
        if not end:
            side = tree.partition(x[ix],v[0],v[1]).astype(bool)
            stack.extend([(v[2],path+'0',ix[~side]),(v[3],path+'1',ix[side])])
        if path not in events:
            continue
        e = events.pop(path)
        rec, chosen = replay_node(tree,x[ix],y[ix],e)
        assert len(ix) == e['n'] and end == (e['state']!='accepted')
        if not end:
            assert np.array_equal(chosen,side)
        top = rec['alternatives'] > 0 and not free[ix].any()
        assert free[ix].all() or not free[ix].any()
        if top:
            free[ix] = True
            merged[ix] = z[ix].min()
        rows.append(dict(**stem,path=path,original=int(e['old_leaf'] is not None),n=len(ix),
                         state=e['state'],top=int(top),**rec))
    assert not events
    _, code = np.unique(merged,return_inverse=True)
    return rows, code.ravel(), free


def compare(y, q, z, code, free, prefix, target, leader):
    joint = ids(q,prefix)
    gap, cy, cq = bound(code, joint, y, target, leader, int(code.max())+1)
    first = np.unique(code, return_index=True)[1]
    assert np.array_equal(free[first][code], free)
    total = float(np.where(free[first], np.minimum(cy,cq), gap).sum())
    # Check without vectorized contingency routines.
    check = 0.
    for k, a in enumerate(first):
        ix = code==k
        outcome = y[ix].tolist()
        u,v = target[ix].tolist(), leader[ix].tolist()
        h = conditional(outcome, v)
        if free[a]:
            orig = [tuple(x) for x in q[prefix][:,ix].T.tolist()]
            diff = min(h-conditional(outcome,list(zip(orig,u))), conditional(u,v))
        else:
            assert len(np.unique(z[ix])) == 1
            diff = h-conditional(outcome, u)
        check += diff*len(u)/len(y)
    assert abs(total-check) < 1e-11
    return total, abs(total-check)


def run(root):
    rows, bounds = [], []
    cfg = read(root/'config.json')
    dest = root/'proposal_choices.json'
    assert not dest.exists()
    for folder, h in read(root/'frozen.json').items():
        if not folder.startswith('Edge/') or folder.split('/')[-1] not in ('1','3'):
            continue
        path = root/folder/'choices.json'
        assert sha(path)==h
        r = read(path)
        stem = dict(ds='Edge', k=8, seed=r['seed'], fold=r['fold'], p=r['p'])
        case = r['cases']['8']
        src = Path(cfg['source'])
        tr = c.resolve(src,'Edge',folder.split('/')[1],r['p'])[0]
        y = np.load(src/'Edge/y.npy',mmap_mode='r')[tr]
        assert sha(c.P1/folder/'q.npy')==r['q_sha256']
        q = np.load(c.P1/folder/'q.npy',mmap_mode='r')
        col = r['names'].index
        prefix = [col(t) for t in case['prefix']]
        x,_,_,z,_,_,trace = make_trees(q,prefix,y)
        assert trace == case['traces']['full']
        events, code, free = audit(x,y,z,trace,stem)
        rows.extend(events)
        if r['p'] != 1:
            continue
        winner = case['methods']['G1']['field']
        for target in ['icmp.checksum','udp.stream']:
            assert target in case['candidates'] and target != winner
            value,error = compare(y,q,z,code,free,prefix,q[col(target)],q[col(winner)])
            bounds.append(dict(**stem,leader=winner,field=target,allowed=int(free.sum()),n=len(y),
                               rerank=value,error=error))
    assert len(bounds)==30
    save(dest,dict(frozen=sha(root/'frozen.json'),script=sha(Path(__file__)),rows=rows,bounds=bounds))
    print(len(rows),'replayed events',len(bounds),'training bounds',sha(dest))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(args.root)
