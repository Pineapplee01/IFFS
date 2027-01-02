"""Bind training bounds and X group-weight sensitivity to the frozen G1 export.

Both analyses are post hoc. This script never changes a ranking, threshold or test prediction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reports.ball_generation_report import ROOT, EPS, check, digest, read, sha


def limits(out, data, counted):
    key = ['ds', 'p', 'k', 'seed', 'fold']
    u = pd.DataFrame(data['rows'])
    assert counted['values'] == 4 * len(u) == 1360 and counted['error'] < 1e-11
    assert not u.duplicated(key + ['leaf', 'field']).any()
    assert set(u.field) == {'icmp.checksum', 'udp.stream'}
    assert (u.groupby(key + ['leaf']).size() == 2).all()
    check(u.cap, np.minimum(u.cap_y, u.cap_q))
    assert (u.cap >= u.gap - 1e-10).all()
    leaves = pd.read_csv(out/'edge_leaves.csv')
    leaves = leaves.query("ds=='Edge' and stage=='fit' and p==1 and k==8")
    assert len(leaves) == 170
    u = u.merge(leaves[key+['leaf', 'reason', 'count', 'mass', 'path']],
                on=key+['leaf'], how='outer', validate='many_to_one', indicator=True)
    assert (u.pop('_merge') == 'both').all()
    assert set(u.reason) == {'size', 'indivisible', 'no_axis', 'no_valid', 'bic', 'rejected'}
    sets = {'retry': ['no_valid'], 'no_split': ['no_axis', 'no_valid'],
            'bic_only': ['bic', 'rejected'],
            'with_bic': ['no_axis', 'no_valid', 'bic', 'rejected']}
    for name, allowed in sets.items():
        # Retain the exact gap in leaves that the hypothetical procedure cannot modify.
        u[name] = u.cap.where(u.reason.isin(allowed), u.gap)
    cols = ['gap', *sets]
    by = u.groupby(key+['leader', 'field'], as_index=False)[cols].sum()
    scores = pd.read_csv(out/'candidates.csv')
    scores = scores.query("ds=='Edge' and p==1 and k==8")[key+['field','G1','G1_rank']]
    by = by.merge(scores, on=key+['field'], validate='one_to_one')
    by = by.merge(scores.rename(columns={'field':'leader','G1':'winning','G1_rank':'best_rank'}),
                  on=key+['leader'], validate='many_to_one')
    assert len(by) == 30 and (by.best_rank == 1).all()
    check(by.gap, by.G1 - by.winning)
    assert (np.diff(by[['gap','retry','no_split','with_bic']].to_numpy(), axis=1) >= -1e-10).all()
    assert (by.bic_only >= by.gap - 1e-10).all() and (by.with_bic >= by.bic_only - 1e-10).all()
    # Either target may win. Nonnegative upper bounds are inconclusive even for two fields.
    both = by.groupby(key+['leader'], as_index=False)[cols].max()
    assert len(both) == 15 and (both.gap < -EPS).all()
    ruled = {}
    for name in sets:
        both[name+'_excluded'] = (both[name] < -EPS).astype(int)
        ruled[name] = int(both[name+'_excluded'].sum())
    return {'limit_leaves': u.sort_values(key+['leaf','field']),
            'limit_targets': by, 'limits': both}, ruled


def sensitivity(out, switches, group):
    changes = pd.read_csv(out/'changes.csv').query("ds=='X' and p==10 and k==5")
    assert len(changes) == 15 and (changes.changed == 0).sum() == group['same'] == 12
    assert (changes.loc[changes.changed == 0, 'f1_delta'].abs() <= EPS).all()
    ordinary = pd.read_csv(out/'folds.csv').query(
        "ds=='X' and k==5 and p==10 and method in ['GB','G1']").set_index(['seed','fold','method'])
    keys = ['seed', 'fold']
    raw, coverage, metrics = [], [], []
    for s in switches['switched']:
        raw.append({k:v for k,v in s.items() if k != 'coverage'})
        for field, values in s['coverage'].items():
            coverage.append(dict(seed=s['seed'], fold=s['fold'], field=field, **values))
    for row in group['cases']:
        agg = {k:v for k,v in row.items() if k != 'metrics'}
        for name, m in row['metrics'].items():
            cm = np.asarray(m['weighted'])
            assert cm.shape == (19,19) and (cm >= 0).all()
            assert abs(cm.sum()-row['groups']) < 1e-5
            check(np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))), m['balanced'])
            record = ordinary.loc[(row['seed'],row['fold'],name)]
            assert record.tag == m['tag']
            check(record.f1, m['normal'])
            for kind in ['normal', 'balanced']:
                agg[name+'_'+kind] = m[kind]
        for kind in ['normal', 'balanced']:
            check(agg[kind+'_delta'], 100*(agg['G1_'+kind] - agg['GB_'+kind]))
        metrics.append(agg)
    u = pd.DataFrame(raw).merge(pd.DataFrame(metrics), on=keys+['added'],
                                 suffixes=('_affected','_test'), validate='one_to_one')
    u = u.merge(changes[keys+['old','new','f1_delta']], on=keys+['old','new'], validate='one_to_one')
    assert len(u) == 3 and (u.largest_group == u.largest_added).all()
    assert (u.new_errors - u.old_errors == u.added - u.fixed).all()
    check(u.normal_delta, u.f1_delta)
    for kind in ['normal','balanced']:
        check(u[kind+'_delta'].sum()/15, group['means'][kind])
    check(changes.f1_delta.mean(), group['means']['normal'])
    overlap = pd.DataFrame(switches['overlap']).merge(
        pd.DataFrame(group['same_largest']).rename(columns={'a':'seed1','b':'seed2','same':'same_largest'}),
        on=['seed1','seed2'], validate='one_to_one')
    assert len(overlap) == 3 and overlap.same_largest.sum() == 1
    idx = u.set_index('seed')
    for pair in overlap.itertuples():
        a,b = idx.loc[pair.seed1],idx.loc[pair.seed2]
        assert pair.records+pair.union == a.added+b.added
        if pair.same_largest:
            assert a.group_n == b.group_n and a.group_source == b.group_source
            assert pair.records >= a.largest_added+b.largest_added-a.group_n
    return {'x_switch':u.sort_values(keys), 'x_coverage':pd.DataFrame(coverage).sort_values(keys+['field']),
            'x_overlap':overlap.sort_values(['seed1','seed2'])}, group['means']



def freedom(out, data, tabs):
    """Check how many tried starts led to distinct positive partitions, never reselect."""
    key = ['ds','p','k','seed','fold']
    raw = pd.DataFrame(data['rows'])
    ev = pd.read_csv(out/'events.csv').query(
        "ds=='Edge' and p in (1,3) and k==8 and side=='full'")
    idx = key + ['path','original','state','n','starts','valid']
    assert len(raw) == len(ev) == 433
    assert len(raw.merge(ev[idx], on=idx, validate='one_to_one')) == len(raw)
    assert (raw.positive <= raw.distinct).all() and (raw.distinct <= raw.valid).all()
    assert (raw.alternatives == raw.positive - (raw.state=='accepted').astype(int)).all()
    raw['mutable'] = (raw.alternatives>0).astype(int)
    raw['multi'] = (raw.distinct>1).astype(int)
    raw['top_n'] = raw['n'] * raw.top
    folds = raw.groupby(key, as_index=False).agg(nodes=('path','size'),mutable=('mutable','sum'),
                                                top=('top','sum'),allowed=('top_n','sum'))
    parts = pd.read_csv(out/'partitions.csv').query(
        "ds=='Edge' and p in (1,3) and k==8 and side=='full'")
    folds = folds.merge(parts[key+['n']], on=key, validate='one_to_one')
    assert len(folds) == 30 and (folds.allowed <= folds.n).all()
    folds['allowed_rate'] = folds.allowed / folds.n
    for k, rows in raw.groupby(key):
        changed = set(rows.loc[rows.mutable==1, 'path'])
        top = set(rows.loc[rows.top==1, 'path'])
        assert top == {s for s in changed if not any(s.startswith(t) for t in changed-{s})}
    quality = raw.groupby(['p','original','state'], as_index=False).agg(
        nodes=('path','size'),starts=('starts','sum'),valid=('valid','sum'),
        distinct=('distinct','sum'),positive=('positive','sum'),multiple=('multi','sum'),
        mutable=('mutable','sum'),top=('top','sum'),allowed=('top_n','sum'))
    by = pd.DataFrame(data['bounds'])
    assert len(by) == 30 and by.error.max() < 1e-11
    cols = key+['leader','field']
    full = tabs['limit_targets'].merge(by,on=cols,validate='one_to_one')
    assert len(full)==30 and (full.rerank >= full.gap-1e-10).all()
    stable = full[full.allowed==0]
    check(stable.rerank, stable.gap)
    one = full.groupby(key+['leader','allowed','n'], as_index=False).rerank.max()
    both = tabs['limits'].merge(one,on=key+['leader'],validate='one_to_one')
    assert len(both.merge(folds, on=key+['allowed','n'], validate='one_to_one')) == 15
    both['rerank_excluded'] = (both.rerank < -EPS).astype(int)
    tabs.update(proposal_audit=raw.sort_values(key+['path']), proposal_summary=quality,
                proposal_folds=folds, limits=both, limit_targets=full)
    return int(both.rerank_excluded.sum())

def run(source, out):
    paths = {'proposal_choices':'freedom', 'x_switch':'xcheck', 'group_sensitivity':'groupcheck',
             'training_limits':'limits', 'limit_check':'limitcheck'}
    data, hashes = {}, {}
    for name, code in paths.items():
        path = source.parent/(name+'.json')
        hashes[path.name] = sha(path)
        data[name] = json.loads(path.read_text(encoding='utf-8'))
        assert data[name]['script'] == sha(ROOT/'scripts'/('g1_'+code+'.py'))
    assert data['x_switch']['source'] == sha(source)
    assert data['group_sensitivity']['input'] == hashes['x_switch.json']
    assert data['limit_check']['input'] == hashes['training_limits.json']
    assert data['x_switch']['frozen'] == data['training_limits']['frozen'] == digest(read(source)['frozen.json'])
    bounds, excluded = limits(out, data['training_limits'], data['limit_check'])
    assert data['proposal_choices']['frozen'] == data['training_limits']['frozen']
    excluded['rerank'] = freedom(out, data['proposal_choices'], bounds)
    groups, means = sensitivity(out, data['x_switch'], data['group_sensitivity'])
    tables = {**bounds, **groups}
    checks = dict(script=sha(Path(__file__)), source=sha(source), inputs=hashes,
                  rows={k:len(v) for k,v in tables.items()}, x_delta_pp=means,
                  max_abs_error=data['limit_check']['error'], edge_excluded=excluded)
    for name, df in tables.items():
        df.to_csv(out/(name+'.csv'), index=False)
    (out/'posthoc_checks.json').write_text(json.dumps(checks, indent=2)+'\n', encoding='utf-8')
    print('Verified post hoc analyses', checks['rows'], means, excluded)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('source', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error('assertions required')
    run(args.source, args.out)
