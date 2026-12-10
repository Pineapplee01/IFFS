"""Multiclass and collapsed normal/attack metrics."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def assess(y, pred, class_names, rare_ids):
    labs=np.arange(len(class_names)); cm=confusion_matrix(y,pred,labels=labs)
    support=cm.sum(axis=1)
    rec=np.divide(cm.diagonal(),support,out=np.full(len(labs),np.nan),where=support!=0)
    atk=int(support[1:].sum()); norm=int(support[0])
    val=dict(macro_f1=float(f1_score(y,pred,labels=labs,average='macro',zero_division=0)),
             attack_recall=float(cm[1:,1:].sum()/atk) if atk else np.nan,
             normal_far=float(cm[0,1:].sum()/norm) if norm else np.nan,
             rare_attack_macro_recall=float(np.nanmean(rec[rare_ids])) if np.isfinite(rec[rare_ids]).any() else np.nan)
    classes=[dict(class_id=int(c),label=class_names[c],support=int(support[c]),
             correct=int(cm[c,c]),recall=float(rec[c])) for c in labs]
    return val, classes, cm
