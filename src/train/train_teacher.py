import numpy as np
from ..models.teacher import Teacher
from ..data.dataset import Windows
from ..data.splits import partition_indices
from ..utils.seed import seed_all
from .engine import train_model

def paired_indices(df,split,part):
    idx=partition_indices(df,split,part)
    return idx[df.iloc[idx].has_face.to_numpy(bool)]

def mismatched_face_map(df,ids,seed):
    rng=np.random.default_rng(seed);result={}
    # Match nominal emotion but require another training subject, never validation/test.
    import pandas as pd
    g=df.iloc[ids]
    pools={(int(y),int(s)):x.index.to_numpy() for (y,s),x in g.groupby(["y_true","Subject_ID"])}
    for (y,s),x in pools.items():
        others=[a for (yy,ss),a in pools.items() if yy==y and ss!=s]
        if not others:raise ValueError(f"No different-subject same-label pairing for class {y}, subject {s}")
        result.update(zip(x,rng.choice(np.concatenate(others),size=len(x),replace=True)))
    return {int(i):int(j) for i,j in result.items()}

def fit_teacher(cfg,split,df,root,seed,device,path,variant):
    seed_all(seed)
    tr=paired_indices(df,split,"train");va=paired_indices(df,split,"val")
    fmap=mismatched_face_map(df,tr,seed) if variant=="shuffle_face" else None
    model=Teacher(len(cfg["classes"]),cfg["encoder"],variant)
    return train_model(model,Windows(root,df,tr,face_map=fmap),Windows(root,df,va),cfg,seed,device,path,"teacher",variant=variant)
