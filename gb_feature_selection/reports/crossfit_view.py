"""Produce a self-contained P2 reader from aggregate and per-direction tables."""
import argparse
import json
from pathlib import Path
import pandas as pd


def build(out):
    def records(df):
        return json.loads(df.to_json(orient='records', force_ascii=False, double_precision=9))
    def read(name, columns=None):
        df=pd.read_csv(out/(name+'.csv'))
        return records(df if columns is None else df[columns.split()])
    data={
       'st':read('stability','ds p k comparison method mae mae_sd rho rho_sd rho_valid n first_n unique unique_correct left_zero right_zero left_tied right_tied'),
       'rf':read('rf_summary','ds p method mode u d macro_f1 macro_f1_sd'),
       'seed':read('rf_seeds','ds p method mode seed u d vs_km vs_tree'),
       'groups':read('choice_summary','ds p k method groups ari unseen frozen_lost frozen_choice_gain frozen_choice_joint frozen_joint_zero_n frozen_determined_n'),
       'sample':read('sample_summary'),
       'classes':read('class_summary','ds p method mode label contribution delta_pp'),
       'pair':read('pair_summary','protocol p method mode pair_error'),
       'choices':read('choices','ds p k method seed fold side prefix field fit_choice_gain frozen_choice_gain frozen_choice_joint frozen_choice_joint_h frozen_top frozen_top_count fit_groups'),
       'p1':read('p1_p2','ds p p1_delta'),
       'ctrl':read('control_summary','ds p method frozen_gb frozen_with'),
    }
    data['classes']=[t for t in data['classes'] if t['method']=='GB']
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    html=Path(__file__).with_name('crossfit_view.html').read_text(encoding='utf8')
    (out/'explore.html').write_text(html.replace('/*P2DATA*/',payload),encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('directory',type=Path)
    build(ap.parse_args().directory)
