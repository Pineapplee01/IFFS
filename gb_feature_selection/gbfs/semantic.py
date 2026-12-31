"""Field eligibility never depends on labels, predictive scores or validation data."""
import numpy as np
import pandas as pd
from gbfs.information import global_bins

# Schema is pinned by the source hashes in full_data. Unknown file versions fail there.
RULES = {
    'Edge': {
        'target': 'Attack_label Attack_type',
        'metadata': 'frame.time ip.src_host ip.dst_host arp.src.proto_ipv4 arp.dst.proto_ipv4 icmp.transmit_timestamp',
        'content': 'http.file_data http.request.full_uri http.request.uri.query tcp.options tcp.payload mqtt.msg',
        'ports_reference_policy': 'tcp.srcport tcp.dstport udp.port',
    },
    'X': {'target': 'class1 class2 class3'},
}


def policy(ds, columns, reference=True):
    # reference is retained for old callers. Ferrag-46 is now unconditional.
    reasons = {c: reason for reason, fields in RULES[ds].items() for c in fields.split()}
    if set(reasons) - set(columns):
        raise ValueError(f'schema mismatch: {set(reasons)-set(columns)}')
    return {c: reasons.get(c, 'candidate') for c in columns}


def parse(frame):
    # No column-specific rejection or conversion. Preserve non-numeric tokens.
    out = {}
    for col, raw in frame.items():
        s = raw.str.strip().replace({'': None, '-': None, '?': None, 'nan': None,
                                    'True':'1','False':'0','TRUE':'1','FALSE':'0'})
        out[col] = s
    return pd.DataFrame(out), {k:int(v.isna().sum()) for k,v in out.items()}


def typed(series, tr):
    # Infer on training tokens only. A mixed column remains categorical.
    tokens = pd.Index(series.iloc[tr].dropna().unique())
    def number(t):
        try:
            return float(int(t,16)) if str(t).lower().startswith('0x') else float(t)
        except (ValueError, TypeError, OverflowError):
            return None
    # Isolated malformed tokens must not turn a continuous field into a giant vocabulary.
    bad = [t for t in tokens if number(t) is None]
    if not bad or (len(tokens)>256 and series.iloc[tr].dropna().isin(bad).mean() <= .001):
        vals = pd.to_numeric(series, errors='coerce').astype(float)
        if any(str(t).lower().startswith('0x') for t in tokens):
            vals = series.map(number).astype(float)
        return vals.replace([np.inf,-np.inf],np.nan)
    return series.astype('string')


def encode(series, tr, te):
    """One original field -> train and held-out geometry blocks, training information code."""
    series = typed(series, tr)
    a, b = series.iloc[tr], series.iloc[te]
    if a.nunique(dropna=False) <= 1:
        return None
    if not pd.api.types.is_numeric_dtype(series):
        vocab = pd.Index(a.dropna().unique()).sort_values()
        if len(vocab) > 256:
            vocab = a.value_counts().head(255).index.sort_values()
        def index(s):
            idx = vocab.get_indexer(s)
            return np.where(s.isna(), len(vocab), np.where(idx < 0, len(vocab)+1, idx))
        q, test = index(a), index(b)
        eye = np.eye(len(vocab)+2, dtype=np.float32)/np.sqrt(np.float32(2))
        return eye[q], eye[test], q
    x, z = a.to_numpy(float), b.to_numpy(float)
    valid = np.isfinite(x)
    v = x[valid]
    lo, hi, med = v.min(), v.max(), np.median(v)
    def block(t):
        missing = ~np.isfinite(t)
        scaled = (np.where(missing, med, t)-lo)/(hi-lo if hi>lo else 1.)
        data = [np.clip(scaled,0,1)]
        if not valid.all():
            data.append(missing)
        return np.column_stack(data).astype(np.float32)/np.sqrt(np.float32(len(data)))
    q = np.zeros(len(x), dtype=np.int64)
    # Reserve a distinct zero state for nonnegative measurements. Missing is separate.
    if lo == 0 and hi > 0:
        pos = x > 0
        q[pos] = 1 + global_bins(x[pos,None], bins=9).ravel()
    else:
        q[valid] = global_bins(v[:,None]).ravel()
    q[~valid] = q.max()+1
    if np.ptp(q[valid]) == 0 and hi > lo:
        q[valid] = (v > lo).astype(np.int64)
        q[~valid] = 2
    return block(x), block(z), q


def blocks(frame, tr, te):
    result = {}
    for name in frame:
        item = encode(frame[name], tr, te)
        if item is not None:
            result[name] = item
    return result


def combine(left, right):
    """Dense joint states without the legacy radix-10 collision."""
    pair = left.astype(np.int64) * (int(right.max())+1) + right
    return pd.factorize(pair, sort=False)[0]
