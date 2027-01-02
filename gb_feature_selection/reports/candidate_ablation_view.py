"""Build a self-contained C1 reader, including all 300 fixed prefixes."""
import argparse
import json
from pathlib import Path

import pandas as pd
from reports.candidate_ablation_tables import LABEL,ORDER


def build(out):
    def read(file,columns):
        t=pd.read_csv(out/(file+'.csv'),usecols=columns.split())
        return json.loads(t.to_json(orient='records',force_ascii=False,double_precision=9))
    cell='ds p k method '
    data=dict(order=ORDER,label=LABEL,
        summary=read('summary',cell+'f1 f1_sd u d vs_gb vs_gb_sd rare far pair http_n icmp_udp_n near_n port_n process_n vs_gb_wins vs_gb_losses match_gb_n n seeds parent_trigger_n'),
        seeds=read('seeds',cell+'seed f1 u d vs_gb rare far pair'),
        folds=read('folds',cell+'seed fold prefix field tag f1 u d vs_gb near outer_err outer_mode outer_joint pair http error remaining control_a control_b parent'),
        ranking=read('ranking','ds p k seed fold orig guard joint review orig_e orig_e0 orig_r orig_support orig_ctl_a orig_ctl_b orig_main orig_B guard_B joint_B guard_J joint_J orig_J joint_rank_B joint_rank_guard n_down n_candidates'),
        classes=read('class_summary',cell+'label f1 recall contribution_vs_gb f1_vs_gb contribution_vs_joint'))
    text=Path(__file__).with_name('candidate_ablation_view.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (out/'explore.html').write_text(text.replace('/*C1DATA*/',payload),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    build(ap.parse_args().out)

