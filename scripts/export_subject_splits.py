"""Export deterministic split plans independently of the raw EEG recordings.

These files describe the configured protocol, not an original training log.
Teacher eligibility on MAHNOB-HCI and actual paired-window availability must
be verified when the real manifest is provided.
"""
import argparse
from pathlib import Path
import pandas as pd
from src.utils.config import load_config
from src.data.splits import folds, teacher_split

def export_splits(dst="splits"):
    dst=Path(dst);dst.mkdir(parents=True,exist_ok=True)
    for name in ("deap","mahnob"):
        cfg=load_config(f"configs/{name}.yaml")
        outer_rows=[];teacher_rows=[]
        for s in folds(cfg):
            for part in ("train","val","test"):
                outer_rows += [{"Dataset":cfg["dataset"],"Fold":s.fold,
                    "Subject_ID":sid,"Partition":part}
                    for sid in getattr(s,part)]
            if name=="deap":
                t=teacher_split(cfg,s,cfg["video_subjects"])
                for part in ("train","val","test"):
                    teacher_rows += [{"Dataset":cfg["dataset"],"Fold":t.fold,
                      "Subject_ID":sid,"Partition":part,
                      "Internal_validation":int(t.fold==1 and part=="val")}
                      for sid in getattr(t,part)]
        pd.DataFrame(outer_rows).to_csv(dst/f"{name}_outer.csv",index=False)
        if teacher_rows:
            pd.DataFrame(teacher_rows).to_csv(dst/f"{name}_teacher.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="splits")
    export_splits(p.parse_args().out)
