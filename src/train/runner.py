"""Orchestrate independent fold/seed runs; no test-tuned model selection."""
from pathlib import Path
import copy
import numpy as np
from ..data.splits import folds,teacher_split,partition_indices,loso,stimulus_split
from ..data.dataset import Windows
from ..preprocessing.pipeline import read_prepared,fit_fold
from ..eval.permutation import permute_trial_labels
from ..eval.robustness import CONDITIONS,degradation
from ..utils.logger import write_json
from ..utils.checkpoint import load_checkpoint
from ..models.student import Student
from ..models.teacher import Teacher
from ..models.baselines import NAMES
from .engine import infer,save_predictions
from .train_teacher import fit_teacher,paired_indices
from .train_student import fit_student
from .train_baselines import fit_external

VARIANTS=["no_sef","no_bcmi","no_kd","no_attention","instance","shuffle_face","unbalanced"]
def path_for(out,cfg,protocol,name,fold,seed):
    return Path(out)/"checkpoints"/cfg["dataset"]/protocol/name/f"fold_{fold:02d}"/f"seed_{seed}.pt"

def run(cfg,out,device,protocol="primary",models=None,variant="full",fold_ids=None,seeds=None,overrides=None,robustness=False,resume=False):
    _,df=read_prepared(cfg)
    models=models or ["Teacher","Student","EEG-only Baseline"]
    splits=list(loso(cfg)) if protocol=="loso" else folds(cfg)
    if protocol=="stimulus_disjoint":splits=[stimulus_split(s,df.Stimulus_ID.unique()) for s in splits]
    if fold_ids:splits=[s for s in splits if s.fold in fold_ids]
    seeds=seeds or cfg["seeds"]
    for s in splits:
        # The complete split is archived, including model-specific Teacher validation.
        outer_root=fit_fold(cfg,s,"student")
        needs_teacher=bool(set(models)&{"Teacher","Student"})
        t=None;ts=None;teacher_root=None
        if needs_teacher:
            eligible=df.loc[df.has_face.astype(bool),"Subject_ID"].unique()
            ts=teacher_split(cfg,s,eligible)
            teacher_root=fit_fold(cfg,ts,"teacher")
        split_record={"outer":s.__dict__,"teacher":ts.__dict__ if ts else None,"outer_preprocessing":str(outer_root),"teacher_preprocessing":str(teacher_root) if teacher_root else None}
        split_path=Path(out)/"splits"/cfg["dataset"]/protocol/f"fold_{s.fold:02d}.json"
        if needs_teacher or not split_path.exists():write_json(split_path,split_record)
        te=partition_indices(df,s,"test")
        if not len(te):raise ValueError("Empty outer test partition")
        for seed in seeds:
            t=None
            print(f"{cfg['dataset']} {protocol} fold={s.fold} seed={seed} models={models}",flush=True)
            if needs_teacher:
                path=path_for(out,cfg,protocol,"Teacher",s.fold,seed)
                if resume and path.exists():
                    t=Teacher(len(cfg["classes"]),cfg["encoder"],variant).to(device)
                    meta=load_checkpoint(path,t,device)
                    if meta["config"]!=cfg or meta["variant"]!=variant:raise ValueError(f"Different configuration for resumed checkpoint {path}")
                else:t,_=fit_teacher(cfg,ts,df,teacher_root,seed,device,path,variant)
                if "Teacher" in models:
                    t_test=paired_indices(df,ts,"test")
                    r=infer(t,Windows(teacher_root,df,t_test),cfg,seed,device,teacher=True)
                    save_predictions(r,df,cfg,"Teacher",s.fold,seed,protocol,out)
            for name in models:
                if name=="Teacher":continue
                path=path_for(out,cfg,protocol,name,s.fold,seed)
                if name=="Student":
                    if resume and path.exists():
                        m=Student(len(cfg["classes"]),cfg["encoder"]).to(device);meta=load_checkpoint(path,m,device)
                        if meta["config"]!=cfg or meta["variant"]!=variant:raise ValueError(f"Different configuration for resumed checkpoint {path}")
                    else:m,_=fit_student(cfg,s,df,outer_root,seed,device,path,t,teacher_root,variant)
                elif name in ("EEG-only Baseline","Permuted Baseline"):
                    labels=permute_trial_labels(df,partition_indices(df,s,"train"),seed) if name=="Permuted Baseline" else None
                    if resume and path.exists():
                        m=Student(len(cfg["classes"]),cfg["encoder"],True).to(device);meta=load_checkpoint(path,m,device)
                        if meta["config"]!=cfg:raise ValueError(f"Different configuration for resumed checkpoint {path}")
                    else:m,_=fit_student(cfg,s,df,outer_root,seed,device,path,labels=labels,baseline=True)
                elif name in NAMES:m,_=fit_external(name,cfg,s,df,outer_root,seed,device,path,overrides or {})
                else:raise ValueError(name)
                ds=Windows(outer_root,df,te)
                r=infer(m,ds,cfg,seed,device,embeddings=protocol=="primary" and name in ("Student","EEG-only Baseline"))
                save_predictions(r,df,cfg,name,s.fold,seed,protocol,out)
                if robustness and name=="Student" and protocol=="primary":
                    for c in CONDITIONS:
                        r=infer(m,ds,cfg,seed,device,perturb=degradation(c,seed))
                        save_predictions(r,df,cfg,name,s.fold,seed,f"robustness_{c}",out)
                if protocol=="primary" and name in ("Student","EEG-only Baseline"):
                    from ..eval.complexity import benchmark
                    write_json(path.with_suffix(".benchmark.json"),benchmark(m,device))
                del m
            if t is not None and protocol=="primary":
                from ..eval.complexity import benchmark
                write_json(path_for(out,cfg,protocol,"Teacher",s.fold,seed).with_suffix(".benchmark.json"),benchmark(t,device,True))
            del t
