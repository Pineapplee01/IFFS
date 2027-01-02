"""Verify persisted nested sampling independently on a100. Keeps arrays on the host."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.p1_curve import sha, read, save, SCALES, SEEDS, ROOT
from scripts.full_data import SOURCES


def verify(root):
    config = read(root/'config.json')
    checks = {}
    for filename, digest in config['sha256'].items():
        assert sha(Path(filename)) == digest, filename
    for ds in ('Edge', 'X'):
        source = Path(config['source']) / ds
        rawname, n, c, data_sha = SOURCES[ds]
        assert sha(Path('../datasets')/rawname) == data_sha
        meta = read(source/'registry.json')
        g = np.load(source/'groups.npy')
        y = np.load(source/'y.npy')
        assert len(g)==len(y)==n and len(meta['labels'])==c
        sizes = Counter()
        records = []
        for seed in SEEDS:
            cover = np.zeros(n,dtype=int)
            for fold in (1,2,3):
                key = f'{seed}_{fold}'
                d = root / ds / key
                record = read(d/'sample.json')
                assert record['split_sha256']==sha(source/(key+'.npy'))
                assert record['indices_sha256']==sha(d/'sampling.npz')
                split = np.load(source/(key+'.npy'))
                with np.load(d/'sampling.npz') as pack:
                    test,dev,ids,entry,level = (pack[k] for k in ('test','dev','ids','entry','level'))
                np.testing.assert_array_equal(test,np.flatnonzero(split==2))
                np.testing.assert_array_equal(dev,np.flatnonzero(split!=2))
                np.testing.assert_array_equal(np.unique(g[dev]),ids)
                assert not np.intersect1d(ids,g[test]).size
                assert set(entry).issubset(SCALES)
                np.testing.assert_array_equal(level,entry[np.searchsorted(ids,g[dev])])
                cover[test]+=1
                np.testing.assert_array_equal(record['test_counts'],np.bincount(y[test],minlength=c))
                np.testing.assert_array_equal(record['rare'],1+np.argsort(np.bincount(y[dev])[1:],kind='stable')[:3])
                prev = set()
                for sample in record['samples']:
                    p=sample['p']
                    tr = dev[level<=p]
                    assert len(tr)==sample['n']==round(len(dev)*p/100)
                    assert sample['groups']==np.sum(entry<=p)
                    np.testing.assert_array_equal(sample['counts'],np.bincount(y[tr],minlength=c))
                    fit = read(d/str(p)/'fit.json')
                    assert prev.issubset(fit['names'])
                    prev=set(fit['names'])
                    assert len(fit['order'])==12 and len(set(fit['order']))==12
                    assert set(fit['order']).issubset(prev)
                    assert np.load(d/str(p)/'q.npy',mmap_mode='r').shape==(len(prev),len(tr))
                    assert np.load(d/str(p)/'testq.npy',mmap_mode='r').shape==(len(prev),len(test))
                    if p==100:
                        frozen = read(source/(key+'_ranks.json'))['refit']
                        assert frozen['names']==fit['names']
                        assert [fit['names'][j] for j in frozen['ranks']['CMIM']['order'][:12]]==fit['order']
                    sizes[p]+=1
                records.append(dict(seed=seed,fold=fold,split_sha256=record['split_sha256'],
                                    indices_sha256=record['indices_sha256']))
            assert np.all(cover==1)
        assert all(sizes[p]==15 for p in SCALES)
        checks[ds]=dict(n=n,labels=c,groups=len(np.unique(g)),source_sha256=data_sha,
                        audit=records,complete_fits=dict(sizes))
        print(ds,'verified',dict(sizes),flush=True)
    save(root/'sampling_checks.json',checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    verify(parser.parse_args().run)

