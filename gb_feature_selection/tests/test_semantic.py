import unittest
import numpy as np
import pandas as pd
from gbfs.semantic import blocks, combine, parse, policy, RULES
from scripts.semantic_cv import rank


class SemanticTests(unittest.TestCase):
    def test_roles(self):
        for ds in RULES:
            cols = ' '.join(RULES[ds].values()).split()+['measurement']
            roles = policy(ds,cols)
            self.assertEqual([k for k,v in roles.items() if v=='candidate'],['measurement'])

    def test_training_only_and_group_budget(self):
        raw = pd.DataFrame({'Service':['svc'+str(i%17) for i in range(200)]+['new'],
                            'tcp.len':['0']*190+list(map(str,range(1,12))),
                            'constant':['1']*200+['2']})
        tr,te = np.arange(200),np.array([200])
        data = blocks(parse(raw)[0],tr,te)
        self.assertEqual(set(data),{'Service','tcp.len'})
        a,b,q = data['Service']
        self.assertEqual(len(np.unique(q)),17)
        self.assertEqual(b[0].argmax(),18)
        self.assertGreater(len(np.unique(data['tcp.len'][2])),1)
        raw.loc[200,'tcp.len']='999999'
        other = blocks(parse(raw)[0],tr,te)
        for j in data:
            for k in (0,2):
                np.testing.assert_array_equal(data[j][k],other[j][k])
        for mode in ('V5','CMIM','MI','joint','geometry','random','equal_m'):
            order,trace = rank(data,tr%2,mode,37,2)
            self.assertEqual(set(order),set(data))
            self.assertEqual(len(trace),2)

    def test_published_fields(self):
        extra = ['tcp.seq','mqtt.topic','dns.qry.name.len','tcp.checksum']
        cols = ' '.join(RULES['Edge'].values()).split()+extra
        self.assertEqual(sum(v=='candidate' for v in policy('Edge',cols).values()),4)
        self.assertEqual(len(cols)-len(extra),17)
        for c in ['Date','Scr_IP','anomaly_alert','Avg_user_time','Scr_port']:
            self.assertEqual(policy('X',['class1','class2','class3',c])[c],'candidate')

    def test_combination(self):
        self.assertEqual(len(set(combine(np.array([0,1]),np.array([10,0])))),2)

    def test_missing_and_zero(self):
        raw = pd.DataFrame({'n':['-','0','2','0','9'],'FIN or RST':['TRUE','False','?','True','FALSE']})
        data = blocks(parse(raw)[0],np.arange(4),np.array([4]))
        self.assertEqual(len(set(data['n'][2][:3])),3)
        self.assertEqual(len(set(data['FIN or RST'][2])),3)
