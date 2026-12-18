import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,roc_auc_score
from ..data.schema import KEYS,RUN_KEYS

def score(y,p,k):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    if len(y)==0:raise ValueError("Empty evaluation")
    if np.any((y<0)|(y>=k)|(p<0)|(p>=k)):raise ValueError("Class outside label space")
    pre,rec,f1,sup=precision_recall_fscore_support(y,p,labels=np.arange(k),zero_division=0)
    return {"accuracy":100*accuracy_score(y,p),"macro_f1":100*f1.mean(),"macro_recall":100*rec.mean(),"macro_precision":100*pre.mean(),**{f"recall_{i}":100*rec[i] for i in range(k)},**{f"support_{i}":int(sup[i]) for i in range(k)}} 

def read_predictions(path):
    d=pd.read_csv(path,dtype={"Trial_ID":str,"Stimulus_ID":str})
    required=set(RUN_KEYS+KEYS+["y_true","y_pred","has_face"])
    if not required<=set(d):raise ValueError(f"Missing prediction columns: {required-set(d)}")
    if d.duplicated(RUN_KEYS+KEYS).any():raise ValueError("Duplicate per-run window ID")
    return d

def check_probabilities(df,k):
    cols=[f"prob_{i}" for i in range(k)]
    if not set(cols)<=set(df):raise ValueError("Missing predicted probabilities")
    p=df[cols].to_numpy(float)
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError("Invalid probabilities")
    if not np.array_equal(p.argmax(1),df.y_pred.to_numpy()):raise ValueError("Predicted labels inconsistent with probabilities")
    return p

def metric_rows(d,class_counts):
    rows=[]
    for key,g in d.groupby(RUN_KEYS,sort=True):
        k=class_counts[key[0]] if key[1]!="transfer" and not key[1].startswith("merged") else int(g["n_classes"].iloc[0])
        check_probabilities(g,k)
        rows.append(dict(zip(RUN_KEYS,key))|score(g.y_true,g.y_pred,k)|{"n_test":len(g)})
    return pd.DataFrame(rows)

def summarize(rows,group=["Dataset","Protocol","Model"]):
    numerical=[c for c in rows if c not in group+["Fold","Seed"] and pd.api.types.is_numeric_dtype(rows[c])]
    return rows.groupby(group)[numerical].agg(["mean","std","count"]).rename_axis(group).reset_index()

def matched_predictions(df,teacher="Teacher",models=("Student","EEG-only Baseline")):
    sub=df[df.Model==teacher]
    if sub.empty:raise ValueError("No Teacher predictions")
    idx=RUN_KEYS[:2]+["Fold","Seed"]+KEYS
    ref=sub[idx+["y_true"]].rename(columns={"y_true":"ref_y"})
    out=[sub]
    for m in models:
        x=df[df.Model==m].merge(ref,on=idx,how="inner",validate="one_to_one")
        if len(x)!=len(sub) or not (x.y_true==x.ref_y).all():raise ValueError(f"Matched sample mismatch for {m}")
        out.append(x.drop(columns="ref_y"))
    return pd.concat(out,ignore_index=True)
