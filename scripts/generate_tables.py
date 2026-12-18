import argparse
from pathlib import Path
import json,warnings
import pandas as pd,numpy as np
from src.eval.outputs import predictions,CLASSES,save_table,aggregate
from src.eval.metrics import metric_rows,matched_predictions,score
from src.eval.probe import run_probe,discriminant_ratio
from src.eval.statistics import comparison
from src.eval.demographics import gender_gap
from src.eval.loso import subject_results
from src.preprocessing.pipeline import read_prepared
from src.utils.config import load_config
from src.data.splits import folds,partition_indices
from src.data.schema import KEYS

def tables(out,allow_incomplete=False):
    out=Path(out);dst=out/"tables";dst.mkdir(parents=True,exist_ok=True)
    d=predictions(out);counts={k:len(v) for k,v in CLASSES.items()}
    rows=metric_rows(d,counts)
    save_table(rows,dst/"all_run_metrics")
    mets=["accuracy","macro_f1","macro_recall","macro_precision"]+[f"recall_{i}" for i in range(6)]
    summary=aggregate(rows,mets);save_table(summary,dst/"all_summary_metrics")
    primary=d[d.Protocol=="primary"]
    save_table(summary[summary.Protocol=="primary"],dst/"main_performance")
    for ds in CLASSES:
        r=summary[(summary.Dataset==ds)&(summary.Protocol=="primary")].copy()
        if not len(r):continue
        for i,c in enumerate(CLASSES[ds]):
            for ending in ("mean","sd"):
                r.rename(columns={f"recall_{i}_{ending}":f"{c}_{ending}"},inplace=True)
        save_table(r[[c for c in r if not c.startswith("recall_")]],dst/f"{ds}_per_class")
    for protocol,prefix in [("ablation_","ablation"),("sensitivity_","sensitivity"),("robustness_","robustness"),("merged_","transfer")]:
        r=summary[summary.Protocol.str.startswith(protocol)]
        if len(r):save_table(r,dst/prefix)
    for protocol in ["loso","stimulus_disjoint","shuffle_face","trial_permutation"]:
        r=summary[summary.Protocol==protocol]
        if len(r):save_table(r,dst/protocol)
    l=d[d.Protocol=="loso"]
    if len(l):
        subject=subject_results(l);save_table(subject,dst/"loso_per_subject")
        loso_summary=subject.groupby(["Dataset","Model"]).accuracy.agg(["count","mean","std","min","median","max"]).reset_index()
        save_table(loso_summary,dst/"loso_subject_summary")
    if len(primary):
        try: matched=matched_predictions(primary);save_table(aggregate(metric_rows(matched,counts),mets),dst/"matched_teacher_student_baseline")
        except ValueError as e:
            if not allow_incomplete:raise
            warnings.warn(str(e))
    stats=[];demog=[];probes=[];sep=[];prep_comparison=[]
    for ds,c in [("DEAP","deap"),("MAHNOB-HCI","mahnob")]:
        cfg=load_config(f"configs/{c}.yaml");r=primary[primary.Dataset==ds]
        if not len(r):continue
        empirical=r[r.Model=="Student"]
        if not len(empirical):empirical=r[r.Model=="EEG-only Baseline"]
        if not len(empirical):continue
        u=empirical.drop_duplicates(KEYS)
        classdist=u.groupby("y_true").agg(windows=("Window_ID","size")).reset_index()
        trials=u.drop_duplicates(["Subject_ID","Trial_ID"]).groupby("y_true").size().rename("trials")
        classdist=classdist.merge(trials,on="y_true");classdist["class"]=classdist.y_true.map(dict(enumerate(CLASSES[ds])));classdist["percentage"]=100*classdist.windows/classdist.windows.sum()
        save_table(classdist,dst/f"{c}_class_counts")
        paired=u[u.has_face.astype(bool)]
        expected={"DEAP":(1280,70400,46867),"MAHNOB-HCI":(525,5617,5473)}[ds]
        actual=(len(u.drop_duplicates(["Subject_ID","Trial_ID"])),len(u),len(paired))
        prep_comparison.append({"dataset":ds,"actual_trials":actual[0],"reported_trials":expected[0],"actual_windows":actual[1],"reported_windows":expected[1],"actual_paired_windows":actual[2],"reported_paired_windows":expected[2],"matches_reported":actual==expected})
        byfold=u.groupby(["Fold","y_true"]).size().rename("windows").reset_index().merge(u.drop_duplicates(["Subject_ID","Trial_ID"]).groupby(["Fold","y_true"]).size().rename("trials").reset_index(),on=["Fold","y_true"])
        save_table(byfold,dst/f"{c}_class_fold_counts")
        counts_per_subject=u.groupby("Subject_ID").agg(final_eeg=("Window_ID","size"),final_paired=("has_face","sum")).reset_index();save_table(counts_per_subject,dst/f"{c}_subject_counts")
        paired_counts=u.groupby("Fold").agg(eeg_test=("Window_ID","size"),paired_test=("has_face","sum")).reset_index();save_table(paired_counts,dst/f"{c}_test_window_counts")
        # Actual preprocessing audit and majority derived from training only.
        try:
            root,meta=read_prepared(cfg)
            audit=pd.read_csv(root/"trial_audit.csv")
            save_table(audit,dst/f"{c}_trial_audit",tex=False)
            counts_stage=pd.DataFrame([{"stage":"raw_trials","count":len(audit)},{"stage":"valid_eeg_trials","count":int(audit.valid_eeg.sum())},{"stage":"initial_windows","count":audit.n_initial.sum()},{"stage":"eeg_windows","count":audit.n_eeg.sum()},{"stage":"paired_windows","count":audit.n_paired.sum()}]);save_table(counts_stage,dst/f"{c}_preprocessing")
            majority=[]
            for split in folds(cfg):
                tr=meta.iloc[partition_indices(meta,split,"train")];te=meta.iloc[partition_indices(meta,split,"test")]
                maj=int(tr.y_true.mode().min());majority.append({"fold":split.fold,"train_ids":str(split.train),"val_ids":str(split.val),"test_ids":str(split.test),"majority_class":maj,**score(te.y_true,np.full(len(te),maj),len(CLASSES[ds]))})
            save_table(pd.DataFrame(majority),dst/f"{c}_majority_and_folds")
        except FileNotFoundError:
            if not allow_incomplete:raise
            warnings.warn(f"Prepared data not found for {ds}: metadata-based tables omitted")
        for comparator in ["EEG-only Baseline","DSTMNet","EEGSimpleConv"]:
            a=r[r.Model=="Student"];b=r[r.Model==comparator]
            if len(a) and len(b):stats.append(dict(dataset=ds,comparison=f"Student vs {comparator}",**comparison(a,b,cfg["bootstrap_resamples"],cfg["permutations"])))
        for protocol in sorted(d.Protocol.unique()):
            if not protocol.startswith("ablation_"):continue
            a=r[r.Model=="Student"];b=d[(d.Dataset==ds)&(d.Protocol==protocol)&(d.Model=="Student")]
            if len(a) and len(b):stats.append(dict(dataset=ds,comparison=f"Student vs {protocol}",**comparison(a,b,cfg["bootstrap_resamples"],cfg["permutations"])))
        try:
            if len(r[r.Model=="Student"]):demog.append(dict(dataset=ds,**gender_gap(r[r.Model=="Student"],cfg["bootstrap_resamples"],cfg["permutations"])))
        except ValueError as e:
            if not allow_incomplete:raise
            warnings.warn(str(e))
        # Never fit a probe using pooled embeddings from different folds.
        for (name,fold,seed),g in r[r.Model.isin(["Student","EEG-only Baseline"])].groupby(["Model","Fold","Seed"]):
            f=out/"embeddings"/ds/"primary"/name/f"fold_{fold:02d}"/f"seed_{seed}.npz"
            if not f.exists():
                if not allow_incomplete:raise FileNotFoundError(f)
                continue
            with np.load(f) as z:
                emb=z["embedding"];idx=z["indices"]
            # The prediction writer preserves inference order. Verify against original manifest if available.
            try:
                _,meta=read_prepared(cfg)
                assert np.array_equal(meta.iloc[idx][KEYS].astype(str).to_numpy(),g[KEYS].astype(str).to_numpy())
            except FileNotFoundError:
                if not allow_incomplete:raise
            pr,pp=run_probe(emb,g.reset_index(drop=True),cfg["probe_split_seed"])
            pr.update(dataset=ds,model=name,fold=fold,seed=seed);probes.append(pr)
            emotion=discriminant_ratio(emb,g.y_true.to_numpy());identity=discriminant_ratio(emb,g.Subject_ID.to_numpy())
            sep.append({"dataset":ds,"model":name,"fold":fold,"seed":seed,"emotion_ratio":emotion,"subject_ratio":identity,"emotion_to_subject_ratio":emotion/max(identity,1e-12)})
            f=out/"probe_predictions"/ds/name/f"fold_{fold:02d}"/f"seed_{seed}.csv";f.parent.mkdir(parents=True,exist_ok=True);pp.to_csv(f,index=False)
    for name,vals in [("paired_statistics",stats),("demographics",demog),("probe_runs",probes),("embedding_separability",sep),("reported_vs_observed_counts",prep_comparison)]:
        if vals:save_table(pd.DataFrame(vals),dst/name)
    if probes:
        p=pd.DataFrame(probes).rename(columns={"dataset":"Dataset","model":"Model","fold":"Fold","seed":"Seed"});p["Protocol"]="probe"
        save_table(aggregate(p,["accuracy","macro_f1","chance","majority"]),dst/"probe_summary")
        structure=p.drop_duplicates(["Dataset","Fold"])[["Dataset","Fold","K","train_trials","test_trials","train_windows","test_windows","chance","majority"]]
        save_table(structure,dst/"probe_structure")
    bench=[]
    for file in out.glob("checkpoints/**/seed_*.benchmark.json"):
        z=json.loads(file.read_text());z["checkpoint"]=str(file.relative_to(out));bench.append(z)
    if bench:save_table(pd.DataFrame(bench),dst/"complexity",tex=False)
    splitrows=[]
    for f in out.glob("splits/*/primary/fold_*.json"):
        z=json.loads(f.read_text());row={"Dataset":f.parent.parent.name,"Fold":z["outer"]["fold"]}
        for role in ["outer","teacher"]:
            if z.get(role):
                for part in ["train","val","test"]:
                    ids=z[role][part];row[f"{role}_{part}_ids"]=",".join(map(str,ids));row[f"{role}_{part}_count"]=len(ids)
        splitrows.append(row)
    if splitrows:save_table(pd.DataFrame(splitrows),dst/"teacher_and_outer_partitions")
    training=[]
    for f in out.glob("checkpoints/**/seed_*.training.json"):
        z=json.loads(f.read_text());z.pop("config",None);z["checkpoint"]=str(f.relative_to(out));training.append(z)
    if training:save_table(pd.DataFrame(training),dst/"training_cost",tex=False)
    print(f"Generated empirical tables in {dst}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs");p.add_argument("--allow-incomplete",action="store_true");a=p.parse_args();tables(a.out,a.allow_incomplete)
