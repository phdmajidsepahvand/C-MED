import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from src.utils.config import load_config
from src.data.splits import folds
from src.data.schema import KEYS,RUN_KEYS
from src.eval.outputs import predictions,CLASSES,save_table
from src.eval.metrics import check_probabilities
from src.eval.confusion import aggregate_cm

def check(out,strict=False):
    df=predictions(out);problems=[];records=[]
    for key,g in df.groupby(RUN_KEYS):
        try:
            k=int(g.n_classes.iloc[0]);check_probabilities(g,k)
            if g.n_classes.nunique()!=1:raise ValueError("Multiple label spaces in run")
            if g.groupby(["Subject_ID","Trial_ID"]).y_true.nunique().max()!=1:raise ValueError("Trial labels are inconsistent")
            if key[2]=="Teacher" and not g.has_face.astype(bool).all():raise ValueError("Unpaired test window in Teacher")
            records.append(dict(zip(RUN_KEYS,key))|{"n_test":len(g),"n_correct":int((g.y_true==g.y_pred).sum())})
        except (ValueError,KeyError) as e:problems.append(f"{key}: {e}")
    for dataset,g in df[df.Protocol=="primary"].groupby("Dataset"):
        cfg=load_config("configs/deap.yaml" if dataset=="DEAP" else "configs/mahnob.yaml")
        expected_subjects={s.fold:set(s.test) for s in folds(cfg)}
        for fold,fold_df in g.groupby("Fold"):
            full=fold_df[fold_df.Model!="Teacher"]
            for seed,r in fold_df.groupby("Seed"):
                b=r[r.Model=="EEG-only Baseline"]
                if b.empty:b=r[r.Model=="Student"]
                if b.empty:continue
                if set(b.Subject_ID)!=expected_subjects[fold]:problems.append(f"{dataset} fold {fold} seed {seed}: incorrect test subjects")
                base=set(map(tuple,b[KEYS+["y_true"]].to_numpy()))
                paired=set(map(tuple,b.loc[b.has_face.astype(bool),KEYS+["y_true"]].to_numpy()))
                for name,m in r.groupby("Model"):
                    expected=paired if name=="Teacher" else base
                    ids=set(map(tuple,m[KEYS+["y_true"]].to_numpy()))
                    if ids!=expected:problems.append(f"{dataset} fold {fold} seed {seed}: unmatched set {name}")
            for name,m in fold_df.groupby("Model"):
                ids=[set(map(tuple,z[KEYS+["y_true"]].to_numpy())) for _,z in m.groupby("Seed")]
                if any(x!=ids[0] for x in ids[1:]):problems.append(f"{dataset} fold {fold}: sample mismatch over seeds for {name}")
        for name,m in g.groupby("Model"):
            try:
                mean,sd,raw=aggregate_cm(m,len(CLASSES[dataset]))
                assert np.allclose(mean.sum(1),100)
                assert np.isclose(np.trace(mean)/len(mean),m.groupby(["Fold","Seed"])[["y_true","y_pred"]].apply(lambda z: np.mean([np.mean(z.loc[z.y_true==c,"y_pred"]==c)*100 for c in range(len(mean))])).mean())
            except (ValueError,AssertionError) as e:problems.append(f"{dataset} {name}: CM integrity {e}")
        if strict:
            expected_models=["Student","Teacher","EEG-only Baseline"]+([] if dataset=="DEAP" else ["ATCNet","BIOT","Deep4Net","EEGConformer","EEGITNet","EEGNet","EEGSimpleConv","LaBraM","DSTMNet"])
            for name in expected_models:
                m=g[g.Model==name];n=m[["Fold","Seed"]].drop_duplicates().shape[0]
                exp=20 if dataset=="DEAP" and name=="Teacher" else 25
                if n!=exp:problems.append(f"{dataset} {name}: {n}/{exp} runs")
    if strict and set(df.Dataset)!=set(CLASSES):problems.append("Both primary datasets required")
    table=pd.DataFrame(records);save_table(table,Path(out)/"tables"/"prediction_integrity",tex=False)
    report={"valid":not problems,"problems":problems,"checked_runs":len(records)}
    (Path(out)/"tables"/"consistency.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if problems:raise SystemExit(1)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs");p.add_argument("--strict",action="store_true");a=p.parse_args();check(a.out,a.strict)
