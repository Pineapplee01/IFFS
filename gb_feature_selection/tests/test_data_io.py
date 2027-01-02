import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


from gbfs.data_io import demo, load_bundle, prepare, transform_unlabeled_csv


def _source(tmp):
    rows=[]
    for i in range(90):
        rows.append({"uid":f"{i:03d}", "x":float(i % 6), "feat2":f"{i%4}",
                     "const_train":20 if i<60 else i,
                     "class1":"ignored", "label":("normal","a","b")[i%3], "session":str(i)})
    frame=pd.DataFrame(rows); raw=tmp/"raw.csv";frame.to_csv(raw,index=False)
    split=tmp/"idx.npz";np.savez(split,train_idx=np.arange(60),val_idx=np.arange(60,72),test_idx=np.arange(72,90))
    return raw,split,frame


class DataTests(unittest.TestCase):
    def test_demo_seed_provenance(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);tmp_path=Path(temp.name)
        m1=demo(tmp_path/"a",360,seed=11);m2=demo(tmp_path/"b",360,seed=11)
        assert m1["bundle_sha256"]==m2["bundle_sha256"]
        b=load_bundle(tmp_path/"a");assert b.X_train.shape==(216,18) and b.class_names[0]=="normal"
        assert not set(b.train_ids)&set(b.test_ids)
        x=tmp_path/"a"/"bundle.npz"
        x.write_bytes(x.read_bytes()+b"tamper")
        with self.assertRaisesRegex(ValueError,"fingerprint"):load_bundle(tmp_path/"a")


    def test_train_fit_only_and_allowlist(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);tmp_path=Path(temp.name)
        raw,split,df=_source(tmp_path)
        prepare(raw,tmp_path/"a","label","normal",["x","const_train","feat2"],
                id_col="uid",split_path=split,categorical=["feat2"])
        a=load_bundle(tmp_path/"a")
        df.loc[72:,"x"]=1e8
        df.loc[72:,"feat2"]="unseen"
        df.to_csv(raw,index=False)
        prepare(raw,tmp_path/"b","label","normal",["x","const_train","feat2"],
                id_col="uid",split_path=split,categorical=["feat2"])
        b=load_bundle(tmp_path/"b")
        assert "const_train" in b.manifest["dropped_train_constant_or_empty"]
        assert a.feature_names==b.feature_names and np.array_equal(a.X_train,b.X_train)
        assert not any("unseen" in f for f in b.feature_names)
        new=tmp_path/"new.csv";df.iloc[72:][["uid","x","feat2"]].to_csv(new,index=False)
        x_new,ids=transform_unlabeled_csv(tmp_path/"b",new,id_column="uid")
        assert np.array_equal(x_new,b.X_test)
        assert ids.tolist()==b.test_ids.tolist()
        with self.assertRaisesRegex(ValueError,"label, identifier"):
            prepare(raw,tmp_path/"bad","label","normal",["x","class1"],split_path=split)


    def test_splits_and_group_guard(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);tmp_path=Path(temp.name)
        raw,_,df=_source(tmp_path)
        src_ids=[f"{i:03d}" for i in range(90)]
        split=tmp_path/"splits.csv"
        pd.DataFrame({"row_id":src_ids,"split":["train"]*60+["val"]*12+["test"]*18}).to_csv(split,index=False)
        df.loc[61,"session"]=df.loc[3,"session"]
        df.to_csv(raw,index=False)
        with self.assertRaisesRegex(ValueError,"crosses"):
            prepare(raw,tmp_path/"bad","label","normal",["x"],id_col="uid",split_path=split,group_col="session")
        df["time"]=np.arange(90);df.to_csv(raw,index=False)
        m=prepare(raw,tmp_path/"ok","label","normal",["x"],id_col="uid",mode="time",time_col="time",group_col="session")
        assert m["excluded_rows"]==2
        b=load_bundle(tmp_path/"ok")
        assert max(map(int,b.train_ids))<min(map(int,b.val_ids))<min(map(int,b.test_ids))
