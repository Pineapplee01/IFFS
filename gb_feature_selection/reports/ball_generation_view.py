"""Bundle a self-contained viewer. No external scripts, fonts or data requests."""
import argparse
import json
from pathlib import Path
import pandas as pd
from reports.ball_generation_tables import ORDER

def build(folder):
    def table(name,cols):
        v=pd.read_csv(folder/(name+'.csv'))
        return json.loads(v[cols.split()].to_json(orient='records',force_ascii=False,double_precision=11))
    key='ds p k '
    fold=key+'seed fold '
    data=dict(order=ORDER,
        summary=table('summary',key+'method n seeds f1 f1_sd u d vs_gb vs_gb_sd vs_gb_wins vs_gb_losses vs_guard vs_km1 vs_tree1 http_n icmp_udp_n tcp_n near_n pair rare far port_n process_n match_gb_n match_joint_n'),
        effect=table('effects',key+'old_leaves new_leaves test_lost_old test_lost_new interaction G1_guard_vs_guard'),
        folds=table('folds',fold+'method field f1 vs_gb d u pair rare far near'),
        rank=table('ranks',fold+'prefix GB G1 joint GB_guard G1_guard old_leaves new_leaves test_lost_old test_lost_new test_accepted_mass G1_vs_gb GB_pair G1_pair'),
        cand=table('candidates',fold+'field GB G1 GB_rank G1_rank joint joint_rank GB_guard G1_guard GB_guard_rank G1_guard_rank test_GB test_G1 GB_main G1_main'),
        groups=table('partitions',fold+'side old_no_split indivisible no_axis no_valid rejected accepted'),
        classes=table('class_summary',key+'method label f1 f1_vs_gb contribution_vs_gb recall_vs_gb'))
    data['groups']=[q for q in data['groups'] if q['side']=='full']
    html=Path(__file__).with_name('ball_generation_view.html').read_text(encoding='utf8')
    raw=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (folder/'explore.html').write_text(html.replace('/*DATA*/',raw),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    build(ap.parse_args().out)

