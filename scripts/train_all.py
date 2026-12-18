import argparse
from pathlib import Path
from src.utils.config import load_config
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--out",default="outputs");p.add_argument("--device",default="cuda")
    p.add_argument("--mode",choices=["primary","ablations","controls","sensitivity","loso","external","all"],default="primary")
    p.add_argument("--folds",nargs="+",type=int);p.add_argument("--seeds",nargs="+",type=int);p.add_argument("--models",nargs="+");p.add_argument("--epochs",type=int);p.add_argument("--resume",action="store_true")
    p.add_argument("--external-config",default="configs/external_baselines.yaml");p.add_argument("--variant")
    a=p.parse_args()
    from src.train.runner import run,VARIANTS
    from src.models.baselines import NAMES
    import yaml,copy
    cfg=load_config(a.config)
    if a.epochs:cfg["training"]["teacher_epochs"]=cfg["training"]["student_epochs"]=a.epochs
    kwargs=dict(fold_ids=a.folds,seeds=a.seeds,resume=a.resume)
    stages=["primary","ablations","controls","sensitivity","loso"]+(["external"] if cfg["dataset"]=="MAHNOB-HCI" else []) if a.mode=="all" else [a.mode]
    for stage in stages:
        if stage=="primary":run(cfg,a.out,a.device,models=a.models,robustness=True,**kwargs)
        elif stage=="external":
            specs=yaml.safe_load(Path(a.external_config).read_text())
            run(cfg,a.out,a.device,models=a.models or NAMES,overrides=specs,**kwargs)
        elif stage=="ablations":
            for variant in ([a.variant] if a.variant else ["no_sef","no_bcmi","no_kd","no_attention","instance","unbalanced"]):
                run(cfg,a.out,a.device,protocol="ablation_"+variant,models=["Student"],variant=variant,**kwargs)
        elif stage=="controls":
            run(cfg,a.out,a.device,protocol="stimulus_disjoint",**kwargs)
            run(cfg,a.out,a.device,protocol="shuffle_face",models=["Student"],variant="shuffle_face",**kwargs)
            if cfg["dataset"]=="DEAP":run(cfg,a.out,a.device,protocol="trial_permutation",models=["Permuted Baseline"],**kwargs)
        elif stage=="loso":run(cfg,a.out,a.device,protocol="loso",models=["Student","EEG-only Baseline"],**kwargs)
        elif stage=="sensitivity":
            options={"tau":[.03,.15,.30],"temperature":[1,8],"alpha":[.2,.9],"contrastive_weight":[.1,.6],"rank":[8,16,64,128]}
            for key,vals in options.items():
                for v in vals:
                    c=copy.deepcopy(cfg);c["encoder" if key=="rank" else "training"][key]=v
                    run(c,a.out,a.device,protocol=f"sensitivity_{key}_{v}",models=["Student"],**kwargs)
if __name__=="__main__":main()
