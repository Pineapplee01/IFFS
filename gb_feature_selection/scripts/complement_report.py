"""Validate complete fixed-prefix results, then produce paired fold and seed tables."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def build(root, out):
    rows, classes, parts = [], [], []
    seen = {}
    fold = ['ds','seed','fold','k']
    for path in sorted(root.glob('*.json')):
        for r in json.loads(path.read_text()):
            base = {i:r[i] for i in fold + ['method','field','prefix']}
            prefix = r['prefix'].split('|')
            assert len(prefix)==len(set(prefix))==r['k']-1 and r['field'] not in prefix
            assert len(set(r['cols']))==len(prefix)+bool(r['field'])
            if 'groups' in r:
                parts.append({j:v for j,v in r.items() if j not in ['cols','RF','probe']})
            for model in ('probe','RF'):
                if model=='RF' and r['k']!=5:
                    continue
                data = r[model]
                key = tuple(r[i] for i in fold)+(model,tuple(r['cols']))
                assert seen.setdefault(key,data)==data
                rows.append(dict(**base,model=model,**{j:v for j,v in data.items() if j!='recall'}))
                for label,val in data.get('recall',{}).items():
                    classes.append(dict(**base,label=label,recall=val))
    df = pd.DataFrame(rows)
    part = pd.DataFrame(parts)
    main = ['prefix','CMIM','MI','joint','GB','GB_min','GB_raw']
    full = set()
    for ds,s,f,k in itertools.product(('X','Edge'),(42,123,2024,3407,7777),(1,2,3),(2,3,5,8,12)):
        for m in main+(['KM','Tree'] if k==5 else []):
            for model in (['probe','RF'] if k==5 else ['probe']):
                full.add((ds,s,f,k,m,model))
    assert len(df)==len(full) and set(df[fold+['method','model']].itertuples(index=False,name=None))==full
    assert df.groupby(fold).prefix.nunique().eq(1).all()
    metrics = ['macro_f1','loss_bits','normal_far','rare_attack_macro_recall']
    assert np.isfinite(df[metrics]).all().all()
    key = ['ds','model','k','method']
    seeds = df.groupby(key+['seed'])[metrics].mean().reset_index()
    stats = seeds.groupby(key)[metrics].mean()
    stats['sd'] = seeds.groupby(key).macro_f1.std()
    pairs = seeds.merge(seeds.rename(columns={'method':'base'}),on=['ds','model','k','seed'],suffixes=('','_ref'))
    for i in metrics:
        pairs[i] = ((pairs[i+'_ref']-pairs[i]) if i=='loss_bits'
                    else (pairs[i]-pairs[i+'_ref'])*100)
    pairs['wins'] = (pairs.macro_f1>1e-9).astype(int)
    pairs['losses'] = (pairs.macro_f1< -1e-9).astype(int)
    pairs['better_loss'] = (pairs.loss_bits>1e-10).astype(int)
    by = pairs.groupby(key+['base'])
    delta = by[metrics].mean().join(by[['wins','losses','better_loss']].sum())
    delta['ties'] = 5-delta.wins-delta.losses
    delta = delta.rename(columns={'macro_f1':'f1_pp','normal_far':'far_pp',
                                 'rare_attack_macro_recall':'rare_pp','loss_bits':'gain_bits'})
    stats = stats.join(delta.xs('prefix',level='base'))
    part['singleton_frac'] = part.singletons / part.groups
    support = part.groupby(['ds','k','method']).agg(groups=('groups','median'),small_mass=('small_mass','mean'),
        median_size=('median_size','median'),singletons=('singletons','median'),
        singleton_frac=('singleton_frac','mean'),h_y_group=('h_y_group','mean'))
    picks = df[df.model=='RF'].pivot(index=fold,columns='method',values='field')
    agreement = picks.eq(picks.GB,axis=0).groupby(level='ds').sum()
    freqs = df.query("model=='RF' and method!='prefix'").groupby(['ds','method','field']).size()
    out.mkdir(exist_ok=True,parents=True)
    for name,t in dict(scores=df,seeds=seeds,summary=stats.reset_index(),paired=delta.reset_index(),
                       classes=pd.DataFrame(classes),partitions=part,support=support.reset_index(),
                       agreement=agreement.reset_index(),fields=freqs.rename('count').reset_index()).items():
        t.to_csv(out/(name+'.csv'),index=False)
    lines = ['# 固定前缀实验全表', '',
             '每行与同折不加新字段的前缀比较。F1 差以百分点计，胜平负按五个种子配对统计。'
             '交叉熵增益为前缀损失减新增字段后的损失，单位为 bit/条，正值表示改善。'
             '末列为不足五条样本的条件组覆盖的开发样本比例，GB_min 仅统计进一步控制单字段前的粒球。']
    for (ds,model,k), block in stats.reset_index().groupby(['ds','model','k']):
        lines += ['', f'## {ds} · {model} · 预算 {k}', '',
                  '|方法|Macro-F1 ± 种子标准差|F1 差|胜/平/负|交叉熵增益|正常误报率|低频召回|组数中位数|小组覆盖率|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in block.itertuples():
            idx = ds,k,r.method
            size = '—|—'
            if idx in support.index:
                row = support.loc[idx]
                size = f'{row.groups:.0f}|{row.small_mass:.2%}'
            lines.append(f'|{r.method}|{r.macro_f1:.4f} ± {r.sd:.4f}|{r.f1_pp:+.2f}|'
                         f'{r.wins}/{r.ties}/{r.losses}|{r.gain_bits:+.4f}|{r.normal_far:.2%}|'
                         f'{r.rare_attack_macro_recall:.2%}|{size}|')
    (out/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(len(df),len(seen),len(classes))
    print(stats.reset_index().query("model=='RF'").round(4).to_string(index=False))


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
