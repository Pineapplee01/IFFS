"""Generate an offline browser view of the audited P1 tables."""
import argparse
import json
from pathlib import Path

import pandas as pd


def build(out):
    def rows(name,cols):
        df=pd.read_csv(out/(name+'.csv'))[cols.split()]
        return json.loads(df.to_json(orient='records',force_ascii=False,double_precision=8))
    data={
        'summary':rows('summary','ds branch rf p k method macro_f1 macro_f1_sd u d dd u_wins u_ties u_losses d_wins d_ties d_losses rare far loss_bits'),
        'decision':rows('decision','ds branch rf p k u_gb u_joint d dd du_joint simultaneous_seeds'),
        'parts':rows('partitions','ds branch p k method groups small unseen child_unseen tie_folds match_gb matched_groups'),
        'sample':rows('sample_summary','ds p n_min n_max missing_folds'),
        'seed':rows('paired','ds branch rf p k seed d dd u_gb u_joint du_joint simultaneous'),
    }
    data['support']=(rows('support_summary','ds branch k p mixed_mass varying_mass varying_median zero_folds gb_top_gain gb_under_joint gb_zero_folds gb_determined_folds')
                     if (out/'support_summary.csv').is_file() else [])
    picks=pd.read_csv(out/'choices.csv').query("method!='prefix'")
    fields=picks.groupby(['ds','branch','p','k','method','field']).size().rename('n').reset_index()
    data['fields']=fields.sort_values(['n','field'],ascending=[False,True]).to_dict(orient='records')
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    template=Path(__file__).with_name('sample_size_view.html').read_text(encoding='utf8')
    (out/'explore.html').write_text(template.replace('/*P1_TABLES*/',payload),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    build(parser.parse_args().directory)

