import json, tempfile, unittest
from pathlib import Path
import numpy as np
from gbfs.protocol import fit_rows, ids_hash, load_fsnid
from gbfs.reporting import assess


class Protocol(unittest.TestCase):
    def test_reproducible_index_and_external_provenance(self):
        y=np.repeat([0,1,2],50)
        i,j=fit_rows(y,.8,7),fit_rows(y,.8,7)
        self.assertEqual(ids_hash(i),ids_hash(j))
        self.assertNotEqual(ids_hash(i),ids_hash(fit_rows(y,.8,8)))
        req={'seed':7,'dataset_fingerprint':'data-hash','fit_ids_sha256':ids_hash(i),
             'task':'multiclass','class_names':['normal','a','b']}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            f=root/'seed_7.json'
            f.write_text(json.dumps(dict(req,implementation='revision',selected_features=['z','x'])))
            self.assertEqual(load_fsnid(root,req,['x','y','z'])[0],[2,0])
            with self.assertRaises(ValueError):load_fsnid(root,dict(req,fit_ids_sha256='wrong'),['x','y','z'])
    def test_detection_vs_type_classification(self):
        y=np.array([0,0,1,1,2]); p=np.array([0,1,2,0,2])
        results,per,cm=assess(y,p,['normal','scan','flood'],[1,2])
        self.assertAlmostEqual(results['normal_far'],.5)
        self.assertAlmostEqual(results['attack_recall'],2/3)
        self.assertEqual(per[1]['recall'],0.)
