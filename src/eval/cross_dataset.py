"""Train new source-domain head with frozen source EEG encoder.

Target FoldICA/scaler fit on the independent target training partition.
No target labels used by the head. Target Neutral is evaluated for D->M.
"""
from pathlib import Path
import copy
import numpy as np
import torch
from torch import nn
from ..data.splits import folds,partition_indices
from ..data.dataset import Windows
from ..preprocessing.pipeline import read_prepared,fit_fold
from ..models.student import Student
from ..utils.checkpoint import load_checkpoint
from ..utils.seed import seed_all
from ..train.engine import train_model,infer,save_predictions
from ..train.runner import path_for

def merged_labels(cfg,labels):
    return np.array([0,0,1,1] if cfg["dataset"]=="DEAP" else [1,0,0,1,1,2],dtype=int)[labels]
class FrozenHead(nn.Module):
    def __init__(self,source,k):
        super().__init__();self.eeg_encoder=source.eeg_encoder;self.head=nn.Linear(256,k)
        for p in self.eeg_encoder.parameters():p.requires_grad=False
    def forward(self,x):
        self.eeg_encoder.eval()
        with torch.no_grad():z=self.eeg_encoder(x)[1]
        return self.head(z)

def evaluate(source,target,out,device,fold_ids=None,seeds=None):
    _,sdf=read_prepared(source);_,tdf=read_prepared(target)
    sdf=sdf.copy();tdf=tdf.copy()
    sdf.y_true=merged_labels(source,sdf.y_true.to_numpy());tdf.y_true=merged_labels(target,tdf.y_true.to_numpy())
    for s,t in zip(folds(source),folds(target)):
        if fold_ids and s.fold not in fold_ids:continue
        sr=fit_fold(source,s);tr=fit_fold(target,t)
        k=2 if source["dataset"]==target["dataset"]=="DEAP" else 3
        target_k=2 if target["dataset"]=="DEAP" else 3
        sc=copy.deepcopy(source);sc["classes"]=["Positive","Negative","Neutral"][:k]
        tc=copy.deepcopy(target);tc["classes"]=["Positive","Negative","Neutral"][:target_k]
        protocol=f"merged_{source['dataset']}_to_{target['dataset']}"
        for seed in seeds or source["seeds"]:
            for name in ["Student","EEG-only Baseline"]:
                seed_all(seed)
                m=Student(len(source["classes"]),source["encoder"],baseline=name!="Student")
                load_checkpoint(path_for(out,source,"primary",name,s.fold,seed),m,device)
                h=FrozenHead(m,k)
                path=path_for(out,target,protocol,name,t.fold,seed)
                train=Windows(sr,sdf,partition_indices(sdf,s,"train"));val=Windows(sr,sdf,partition_indices(sdf,s,"val"))
                h,_=train_model(h,train,val,sc,seed,device,path,"transfer",variant="frozen")
                test=Windows(tr,tdf,partition_indices(tdf,t,"test"))
                # On MAHNOB->DEAP mask Neutral logit before softmax.
                if target_k==2 and k==3:
                    class MaskNeutral(nn.Module):
                        def __init__(self,base):super().__init__();self.base=base
                        def forward(self,x):return self.base(x)[:,:2]
                    h=MaskNeutral(h)
                r=infer(h,test,tc,seed,device)
                save_predictions(r,tdf,tc,name,t.fold,seed,protocol,out)
