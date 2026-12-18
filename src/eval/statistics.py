import numpy as np,pandas as pd
from ..data.schema import KEYS
from .permutation import sign_flip
def paired(a,b):
    keys=["Fold","Seed"]+KEYS
    a=a[keys+["y_true","y_pred"]];b=b[keys+["y_true","y_pred"]]
    j=a.merge(b,on=keys,validate="one_to_one",suffixes=("_a","_b"))
    if len(j)!=len(a) or len(j)!=len(b) or not (j.y_true_a==j.y_true_b).all():raise ValueError("Comparison requires matched windows and labels")
    j["diff"]=100*((j.y_true_a==j.y_pred_a).astype(float)-(j.y_true_b==j.y_pred_b).astype(float))
    return j
def comparison(a,b,nboot=2000,nperm=10000,seed=13):
    j=paired(a,b);rng=np.random.default_rng(seed)
    run=j.groupby(["Fold","Seed"])["diff"].mean()
    # Average repeated seeds for each original window before resampling.
    u=j.groupby(["Fold"]+KEYS)["diff"].mean().reset_index()
    strata=[z["diff"].to_numpy() for _,z in u.groupby(["Fold","Subject_ID"])]
    fold_of=[f for (f,_),_z in u.groupby(["Fold","Subject_ID"])]
    def estimator(draws):
        vals=[]
        for f in sorted(set(fold_of)):
            vals.append(np.concatenate([v for ff,v in zip(fold_of,draws) if f==ff]).mean())
        return np.mean(vals)
    boot=[estimator([rng.choice(x,len(x),replace=True) for x in strata]) for _ in range(nboot)]
    subject_means=np.array([v.mean() for v in strata])
    subboot=[rng.choice(subject_means,len(subject_means),replace=True).mean() for _ in range(nboot)]
    return dict(paired_runs=len(run),accuracy_gap=run.mean(),window_ci_low=np.quantile(boot,.025),window_ci_high=np.quantile(boot,.975),
                subject_weighted_gap=subject_means.mean(),subject_ci_low=np.quantile(subboot,.025),subject_ci_high=np.quantile(subboot,.975),p_sign_flip=sign_flip(run,nperm,seed))
