from ..models.baselines import make_baseline
from ..utils.seed import seed_all
from ..data.dataset import Windows
from ..data.splits import partition_indices
from .engine import train_model
from pathlib import Path
def fit_external(name,cfg,split,df,root,seed,device,path,overrides):
    train=Windows(root,df,partition_indices(df,split,"train"))
    val=Windows(root,df,partition_indices(df,split,"val"))
    trials=[]
    for lr in cfg["training"]["baseline_lr_grid"]:
        seed_all(seed);m=make_baseline(name,len(cfg["classes"]),overrides)
        cand=Path(path).with_name(f"{Path(path).stem}_lr_{lr:g}.pt")
        m,meta=train_model(m,train,val,cfg,seed,device,cand,"baseline",lr=lr)
        trials.append((meta["val_macro_f1"],cand,meta))
        del m
    _,cand,meta=max(trials,key=lambda x:x[0])
    import torch,shutil
    m=make_baseline(name,len(cfg["classes"]),overrides)
    m.load_state_dict(torch.load(cand,map_location="cpu",weights_only=True)["state_dict"])
    shutil.copyfile(cand,path)
    return m.to(device).eval(),meta
