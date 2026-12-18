import time
from pathlib import Path
import numpy as np,pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from ..data.dataset import Windows,loader
from ..data.schema import KEYS
from ..eval.metrics import score
from ..losses.sef_ca import sef_ca
from ..losses.kd import kd_loss
from ..utils.checkpoint import save_checkpoint
from ..utils.seed import seed_all
from ..utils.logger import write_json

def move(b,device):
    return {k:x.to(device,non_blocking=True) if isinstance(x,torch.Tensor) else x for k,x in b.items()}

def logits_for(model,b,teacher=False):
    if teacher:
        if not b["has_face"].all():raise ValueError("Teacher received unpaired windows")
        return model(b["teacher_eeg"],b["face"],b["frame_mask"])[0]
    return model(b["eeg"])

@torch.no_grad()
def infer(model,ds,cfg,seed,device,teacher=False,perturb=None,embeddings=False):
    if not len(ds):return None
    model.eval();xs=[];ys=[];ps=[];zs=[]
    for b in loader(ds,cfg,seed):
        b=move(b,device)
        if perturb is not None:b["eeg"]=perturb(b["eeg"])
        output=logits_for(model,b,teacher)
        xs.append(b["index"].cpu().numpy());ys.append(b["y"].cpu().numpy());ps.append(output.softmax(-1).cpu().numpy())
        if embeddings:zs.append(model.encode(b["eeg"]).cpu().numpy())
    out=dict(index=np.concatenate(xs),y=np.concatenate(ys),probs=np.concatenate(ps))
    if embeddings:out["embedding"]=np.concatenate(zs)
    return out

def train_model(model,train,val,cfg,seed,device,path,kind,teacher=None,variant="full",lr=None):
    if not(len(train) and len(val)):raise ValueError("Empty train/validation set")
    seed_all(seed);model.to(device)
    is_teacher=kind=="teacher";c=cfg["training"];k=len(cfg["classes"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr or c["teacher_lr" if is_teacher else "student_lr"],weight_decay=c["weight_decay"])
    if teacher is not None:
        teacher.to(device).eval()
        for p in teacher.parameters():p.requires_grad=False
    epochs=c["teacher_epochs" if is_teacher else "student_epochs"]
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=c.get("min_lr",1e-6))
    if str(device).startswith("cuda"):torch.cuda.reset_peak_memory_stats(device)
    best=-float("inf");state=None;history=[];stale=0;started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        for raw in loader(train,cfg,seed+epoch,train=True,balanced=c["class_balanced"] and variant!="unbalanced"):
            b=move(raw,device);optimizer.zero_grad(set_to_none=True)
            if is_teacher:
                out,ze,zf=model(b["teacher_eeg"],b["face"],b["frame_mask"])
                weight=0 if variant=="no_sef" else c["contrastive_weight"]
                loss=F.cross_entropy(out,b["y"])+weight*sef_ca(ze,zf,b["y"],c["tau"],variant=="instance") + c["bilinear_l2"]*model.bcmi.penalty()
            else:
                out=model(b["eeg"])
                if teacher is not None and variant!="no_kd":
                    mask=b["has_face"]
                    with torch.no_grad():
                        tl=teacher(b["teacher_eeg"][mask],b["face"][mask],b["frame_mask"][mask])[0] if mask.any() else None
                    loss=kd_loss(out,b["y"],mask,tl,c["alpha"],c["temperature"])
                else:loss=F.cross_entropy(out,b["y"])
            if not torch.isfinite(loss):raise FloatingPointError(f"Nonfinite loss, {kind} epoch {epoch}")
            loss.backward();optimizer.step();losses.append(float(loss.detach()))
        res=infer(model,val,cfg,seed,device,is_teacher)
        metrics=score(res["y"],res["probs"].argmax(1),k)
        f1=metrics["macro_f1"];history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),**metrics})
        if f1>best:
            best=f1;stale=0;best_epoch=epoch
            state={key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
        else:stale+=1
        scheduler.step()
        if stale>=c["patience"]:break
    if state is None:raise RuntimeError("No validation checkpoint")
    model.load_state_dict(state);model.eval()
    meta={"seed":seed,"kind":kind,"variant":variant,"best_epoch":best_epoch,"val_macro_f1":best,"elapsed_s":time.perf_counter()-started,"parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"config":cfg}
    meta["peak_train_memory_mb"]=torch.cuda.max_memory_allocated(device)/1024**2 if str(device).startswith("cuda") else None
    save_checkpoint(path,model,meta)
    write_json(Path(path).with_suffix(".training.json"),meta)
    pd.DataFrame(history).to_csv(Path(path).with_suffix(".history.csv"),index=False)
    return model,meta
def prediction_frame(result,df,cfg,model,fold,seed,protocol):
    sub=df.iloc[result["index"]][KEYS+["Stimulus_ID","gender","has_face"]].copy()
    sub["Dataset"]=cfg["dataset"];sub["Protocol"]=protocol;sub["Model"]=model;sub["Fold"]=fold;sub["Seed"]=seed
    sub["y_true"]=result["y"];p=result["probs"];sub["y_pred"]=p.argmax(1);sub["n_classes"]=p.shape[1]
    for i in range(p.shape[1]):sub[f"prob_{i}"]=p[:,i]
    return sub
def save_predictions(result,df,cfg,model,fold,seed,protocol,out):
    if result is None:return
    loc=Path(out)/"predictions"/cfg["dataset"]/protocol/model/f"fold_{fold:02d}"
    loc.mkdir(parents=True,exist_ok=True)
    frame=prediction_frame(result,df,cfg,model,fold,seed,protocol)
    frame.to_csv(loc/f"seed_{seed}.csv",index=False)
    if "embedding" in result:
        emb_dir=Path(out)/"embeddings"/cfg["dataset"]/protocol/model/f"fold_{fold:02d}"
        emb_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(emb_dir/f"seed_{seed}.npz",indices=result["index"],embedding=result["embedding"])
