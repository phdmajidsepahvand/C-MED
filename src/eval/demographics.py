import numpy as np,pandas as pd
from .loso import subject_results
def gender_gap(df,nboot=2000,nperm=10000,seed=13):
    if df.gender.isna().any() or (df.gender=="").any():raise ValueError("Provide verified gender metadata for all participants")
    meta=df[["Subject_ID","gender"]].drop_duplicates()
    if meta.Subject_ID.duplicated().any():raise ValueError("Conflicting demographic labels")
    g=subject_results(df).merge(meta,on="Subject_ID",validate="many_to_one")
    lab=g.gender.str.strip().str.lower().replace({"m":"male","f":"female"})
    a=g.loc[lab=="male","accuracy"].to_numpy();b=g.loc[lab=="female","accuracy"].to_numpy()
    if len(a)+len(b)!=len(g) or min(len(a),len(b))<2:raise ValueError("Need verified male/female groups for the article analysis")
    rng=np.random.default_rng(seed);gap=a.mean()-b.mean()
    boot=[rng.choice(a,len(a),replace=True).mean()-rng.choice(b,len(b),replace=True).mean() for _ in range(nboot)]
    pool=np.r_[a,b];null=[]
    for _ in range(nperm):
        p=rng.permutation(pool);null.append(p[:len(a)].mean()-p[len(a):].mean())
    return {"n_male":len(a),"n_female":len(b),"male_accuracy":a.mean(),"female_accuracy":b.mean(),"gap":gap,"low":np.quantile(boot,.025),"high":np.quantile(boot,.975),"p":(1+np.sum(np.abs(null)>=abs(gap)))/(nperm+1)}
