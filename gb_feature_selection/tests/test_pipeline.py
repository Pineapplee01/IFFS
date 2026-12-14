from pathlib import Path
import tempfile, unittest
import json
from types import SimpleNamespace
import numpy as np, pandas as pd
from gbfs.experiment import fit, evaluate, DEFAULT


class EndToEnd(unittest.TestCase):
    def test_frozen_scoring(self):
        r=np.random.default_rng(2)
        x=r.normal(size=(360,7)).astype('float32')
        y=np.digitize(x[:,2],[-.4,.4])
        b=SimpleNamespace(X_train=x[:220],y_train=y[:220],X_val=x[220:280],y_val=y[220:280],
              X_test=x[280:],y_test=y[280:],train_ids=np.arange(220).astype(str),feature_names=list('abcdefg'),
              class_names=['normal','first','second'],fingerprint='fixture',normal_id=0)
        cfg={**DEFAULT,'seeds':[2],'n_trees':7,'fallback_k':3,'min_leaf':10,'methods':['gb_purity','gb_geometry','cmim']}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run';fit(b,cfg,out)
            self.assertEqual(set(pd.read_csv(out/'result.csv').split),{'validation'})
            self.assertEqual(pd.read_csv(out/'fields.csv').groupby('method').size().tolist(),[3]*3)
            evaluate(b,out)
            self.assertEqual(set(pd.read_csv(out/'result.csv').split),{'validation','test'})
            with self.assertRaises(ValueError):evaluate(b,out)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'canonical'
            fit(b,{**cfg, 'model_order':'original', 'purity_mode':'bic'},out)
            fields=pd.read_csv(out/'fields.csv')
            for model in json.loads((out/'run_meta.json').read_text())['models']:
                chosen=fields[fields.method==model['method']].field.tolist()
                self.assertEqual(model['features'], sorted(chosen))
                self.assertEqual(model['indices'], sorted(model['indices']))
            evaluate(b,out)
