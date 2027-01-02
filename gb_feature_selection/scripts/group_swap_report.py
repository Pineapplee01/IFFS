"""Summarise a complete group_swap run. Usage: group_swap_report.py RUN [OUTPUT]."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BUDGETS = (5, 8)
KEY = ['ds', 'k', 'ranker']
FOLD = ['ds', 'k', 'seed', 'fold']


def collect(root):
    rows, traces, classes, seen = [], [], [], set()
    for f in sorted(root.glob('*/*_rank.json')):
        r = json.loads(f.read_text())
        seed, fold = map(int, r['key'].split('_'))
        base = dict(ds=r['ds'], seed=seed, fold=fold, ranker=r['ranker'])
        if (r['ds'] != f.parent.name or len(set(r['order'])) != len(r['order'])
                or len(r['order']) != len(r['fields']) or len(r['order']) < max(BUDGETS)
                or [t['step'] for t in r['trace']] != list(range(1, len(r['order']) + 1))):
            raise ValueError(f'Invalid ranking: {f}')
        for t, field in zip(r['trace'], r['fields']):
            stops = t.get('stops', {})
            if stops and sum(stops.values()) != t['groups']:
                raise ValueError(f'Inconsistent leaf counts: {f}')
            traces.append(dict(**base, field=field, **{k: v for k, v in t.items() if k != 'stops'},
                               **{'stop_' + k: v for k, v in stops.items()}))
        for k in BUDGETS:
            cols = sorted(r['order'][:k])
            tag = '-'.join(map(str, cols))
            path = f.parent / 'eval' / f"{r['key']}_{tag}.json"
            e = json.loads(path.read_text())
            if e['cols'] != cols or len(e['labels']) != len(e['recall']):
                raise ValueError(f'Inconsistent evaluation: {path}')
            seen.add(path)
            rows.append(dict(**base, k=k, macro_f1=e['macro_f1'], rare=e['rare_attack_macro_recall'],
                             far=e['normal_far'], set=tuple(cols), fields='|'.join(r['fields'][:k]),
                             seconds=sum(t['seconds'] for t in r['trace'][:k]),
                             reproduces=r['reproduces_frozen'],
                             **{j: e[j] for j in ('attack_recall', 'balanced_accuracy', 'worst_recall',
                                                  'fit_seconds', 'predict_seconds', 'loss')}))
            for label, recall in zip(e['labels'], e['recall']):
                classes.append(dict(**base, k=k, label=label, recall=recall))
    df = pd.DataFrame(rows)
    if df.empty or df.duplicated(FOLD + ['ranker']).any():
        raise ValueError('Empty or duplicate rankings')
    expected = df['ranker'].nunique()
    if not df.groupby(FOLD).size().eq(expected).all():
        raise ValueError('Incomplete ranker coverage across folds')
    if not {'CMIM', 'gb_gini:ball'}.issubset(df.ranker):
        raise ValueError('Missing CMIM or gb_gini:ball reference')
    if df.reproduces.eq(False).any():
        raise ValueError('A reference ranking differs from the frozen run')
    if not np.isfinite(df[['macro_f1', 'rare', 'far', 'seconds']]).all().all():
        raise ValueError('Non-finite summary inputs')
    print('Ranks, unique evaluations:', len(rows) // len(BUDGETS), len(seen))
    return df, pd.DataFrame(traces), pd.DataFrame(classes)


def report(root, out):
    df, tr, classes = collect(root)
    cmim = df[df.ranker == 'CMIM'][FOLD + ['set']].rename(columns={'set': 'cmim_set'})
    df = df.merge(cmim, on=FOLD, validate='many_to_one')
    df['same_as_CMIM'] = df['set'] == df.pop('cmim_set')
    seeds = df.groupby(KEY + ['seed'])[['macro_f1', 'rare', 'far']].mean().reset_index()
    summ = seeds.groupby(KEY).agg(f1=('macro_f1', 'mean'), sd=('macro_f1', 'std'),
                                  rare=('rare', 'mean'), far=('far', 'mean'))
    summ = summ.join(df.groupby(KEY).agg(same_as_CMIM=('same_as_CMIM', 'sum'),
                                         median_seconds=('seconds', 'median')))
    def jaccard(values):
        pairs = itertools.combinations(map(set, values), 2)
        scores = [len(a & b) / len(a | b) for a, b in pairs]
        return np.mean(scores) if scores else np.nan
    summ['jaccard'] = df.groupby(KEY)['set'].agg(jaccard)
    # MI and CMIM use constant placeholder IDs, not fitted partitions.
    windows = pd.concat([tr[tr.step.between(2, k) & ~tr.ranker.isin(['MI', 'CMIM'])].assign(k=k)
                         for k in BUDGETS])
    windows['single'] = windows['groups'].eq(1)
    summ = summ.join(windows.groupby(KEY).agg(median_groups=('groups', 'median'),
                                              single_frac=('single', 'mean')))
    last = windows[windows.step == windows.k]
    summ = summ.join(last.groupby(KEY).agg(last_groups=('groups', 'median'),
                                           last_single=('single', 'sum'), last_entropy=('h_y_g', 'mean')))
    # A group-count match on a different selected prefix is not a fixed-input comparison.
    end = last[FOLD + ['ranker', 'groups']].merge(df[FOLD + ['ranker', 'fields', 'set']],
                                                 on=FOLD + ['ranker'], validate='one_to_one')
    end['prefix'] = end.fields.map(lambda s: tuple(s.split('|')[:-1]))
    end['rule'] = end.ranker.str.partition(':')[2]
    ref = end[end.ranker.str.startswith('gb_gini:')]
    matches = end.merge(ref, on=FOLD + ['rule'], suffixes=('', '_ref'), validate='many_to_one')
    matches['same_order'] = matches.prefix == matches.prefix_ref
    matches['same_prefix'] = matches.prefix.map(frozenset) == matches.prefix_ref.map(frozenset)
    matches['same_groups'] = matches['groups'] == matches.groups_ref
    matches['matched'] = matches.same_prefix & matches.same_groups
    matches['same_selected'] = matches['set'] == matches.set_ref
    matches = matches.groupby(KEY)[['same_order', 'same_prefix', 'same_groups', 'matched',
                                    'same_selected']].sum().reset_index()
    paired = seeds.merge(seeds.rename(columns={'ranker': 'base'}), on=['ds', 'k', 'seed'],
                         suffixes=('', '_base'))
    for col in ['macro_f1', 'rare', 'far']:
        paired[col + '_pp'] = 100 * (paired[col] - paired[col + '_base'])
    delta = paired.macro_f1_pp
    paired['win'] = delta > 1e-9
    paired['loss'] = delta < -1e-9
    comparisons = paired.groupby(KEY + ['base']).agg(
        f1_pp=('macro_f1_pp', 'mean'), rare_pp=('rare_pp', 'mean'), far_pp=('far_pp', 'mean'),
        wins=('win', 'sum'), losses=('loss', 'sum'), n=('seed', 'size'))
    comparisons['ties'] = comparisons.n - comparisons.wins - comparisons.losses
    for base in ('CMIM', 'gb_gini:ball'):
        ref = comparisons.xs(base, level='base')
        summ = summ.join(ref[['f1_pp', 'wins', 'losses']].rename(
            columns={'f1_pp': 'vs_' + base, 'wins': 'wins_' + base, 'losses': 'loss_' + base}))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in dict(scores=df, traces=tr, classes=classes, seeds=seeds,
                            matched=matches, paired=comparisons.reset_index(), summary=summ.reset_index()).items():
        table.to_csv(out / (name + '.csv'), index=False)
    print('Frozen reproduction:', df.dropna(subset=['reproduces']).groupby('ranker').reproduces.all().to_dict())
    print(summ[['f1', 'rare', 'far', 'vs_CMIM', 'wins_CMIM', 'loss_CMIM']].round(4).to_string())


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]))
