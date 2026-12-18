import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score
def split_probe(meta,seed=13):
    """Same split for both models and all seeds; disjoint trials, same identities."""
    rng=np.random.default_rng(seed);test=[]
    for sid,g in meta.groupby("Subject_ID",sort=True):
        trials=np.array(sorted(g.Trial_ID.astype(str).unique()))
        if len(trials)<2:raise ValueError(f"Subject {sid} has <2 trials")
        n=max(1,min(len(trials)-1,round(.2*len(trials))))
        held=set(rng.choice(trials,size=n,replace=False))
        test.extend(g.index[g.Trial_ID.astype(str).isin(held)])
    te=meta.index.isin(test)
    return ~te,te
def run_probe(embedding,meta,seed=13):
    if len(embedding)!=len(meta):raise ValueError("Embedding and metadata length mismatch")
    tr,te=split_probe(meta,seed);y=meta.Subject_ID.to_numpy();classes=np.unique(y)
    if len(classes)<2:raise ValueError("Probe needs >1 subject")
    model=LogisticRegression(C=1.,solver="lbfgs",max_iter=1000)
    model.fit(embedding[tr],y[tr]);pred=model.predict(embedding[te])
    count=meta.loc[tr,"Subject_ID"].value_counts()
    maj=min(count[count==count.max()].index)
    result={"K":len(classes),"train_trials":len(meta.loc[tr,["Subject_ID","Trial_ID"]].drop_duplicates()),"test_trials":len(meta.loc[te,["Subject_ID","Trial_ID"]].drop_duplicates()),"train_windows":int(tr.sum()),"test_windows":int(te.sum()),"chance":100/len(classes),"majority":100*np.mean(y[te]==maj),"accuracy":100*accuracy_score(y[te],pred),"macro_f1":100*f1_score(y[te],pred,average="macro",labels=classes,zero_division=0),"optimizer_iterations":int(model.n_iter_.max()),"converged":bool(model.n_iter_.max()<1000)}
    predictions=meta.loc[te,["Subject_ID","Trial_ID","Window_ID"]].copy();predictions["pred_subject"]=pred
    return result,predictions
def discriminant_ratio(z,y):
    z=np.asarray(z,dtype=float);mu=z.mean(0);between=within=0.
    for c in np.unique(y):
        a=z[y==c];center=a.mean(0)
        between+=len(a)*np.square(center-mu).sum()
        within+=np.square(a-center).sum()
    return float(between/max(within,1e-12))
