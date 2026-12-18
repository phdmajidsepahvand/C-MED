import numpy as np
from ..data.schema import KEYS
def permute_trial_labels(df,indices,seed):
    """Shuffle whole trial labels within training subjects only."""
    rng=np.random.default_rng(seed);labels=df.y_true.to_numpy().copy()
    tr=df.iloc[indices]
    for sid,sg in tr.groupby("Subject_ID"):
        unique=sg.groupby("Trial_ID").y_true.agg(["first","nunique"])
        if (unique["nunique"]!=1).any():raise ValueError("Nonconstant label within trial")
        mapping=dict(zip(unique.index,rng.permutation(unique["first"])))
        labels[sg.index]=sg.Trial_ID.map(mapping).to_numpy()
    return labels

def sign_flip(differences,n=10000,seed=13):
    d=np.asarray(differences,float)
    if not len(d):raise ValueError("No paired runs")
    rng=np.random.default_rng(seed);obs=abs(d.mean())
    b=0
    for _ in range(n):
        b+=abs((d*rng.choice([-1,1],size=len(d))).mean())>=obs-1e-12
    return (b+1)/(n+1)
