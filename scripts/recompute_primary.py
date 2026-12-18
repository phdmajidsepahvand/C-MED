"""Recompute the primary performance/per-class/matched results using only CSV predictions.

No prepared EEG, embeddings or model weights are required. The output files
contain observed metrics only, not literature figures.
"""
import argparse
from pathlib import Path
from src.eval.outputs import predictions,CLASSES,aggregate,save_table
from src.eval.metrics import metric_rows,matched_predictions
from src.data.schema import KEYS
from scripts.consistency_check import check

def recompute(out="outputs", allow_incomplete=False):
    out=Path(out)
    check(out,strict=not allow_incomplete)
    primary=predictions(out).query("Protocol == 'primary'").copy()
    if primary.empty:raise ValueError("No primary predictions")
    dst=out/"recomputed_primary"
    class_counts={d:len(c) for d,c in CLASSES.items()}
    fields=["accuracy","macro_f1","macro_recall","macro_precision"]
    runs=metric_rows(primary,class_counts)
    save_table(runs,dst/"per_run")
    save_table(aggregate(runs,fields),dst/"overall")
    for ds,classes in CLASSES.items():
        subset=primary[primary.Dataset==ds]
        if subset.empty:continue
        class_metrics=fields+[f"recall_{i}" for i in range(len(classes))]
        row=aggregate(runs[runs.Dataset==ds],class_metrics)
        for i,c in enumerate(classes):
            row=row.rename(columns={f"recall_{i}_mean":c+"_recall_mean",
                f"recall_{i}_sd":c+"_recall_sd"})
        save_table(row,dst/f"{ds}_per_class")
        s=subset[subset.Model=="Student"]
        if not s.empty:
            u=s.drop_duplicates(KEYS)
            counts=u.groupby("y_true").size().rename("windows").reset_index()
            trials=u.drop_duplicates(["Subject_ID","Trial_ID"]).groupby("y_true").size().rename("trials")
            counts=counts.merge(trials,on="y_true")
            counts["class"]=counts.y_true.map(dict(enumerate(classes)))
            counts["percentage"]=100*counts.windows/counts.windows.sum()
            save_table(counts,dst/f"{ds}_class_counts")
        if not subset[subset.Model=="Teacher"].empty:
            matched=matched_predictions(subset)
            m=metric_rows(matched,class_counts)
            save_table(m,dst/f"{ds}_matched_per_run")
            save_table(aggregate(m,class_metrics),dst/f"{ds}_matched")
    # Other internal experiments (e.g. ablations) can also be recomputed from
    # their deposited predictions separately from the primary comparison.
    full=predictions(out)
    other=full[full.Protocol.str.startswith("ablation_")]
    if not other.empty:
        ab=metric_rows(other,class_counts)
        save_table(ab,dst/"ablation_per_run")
        save_table(aggregate(ab,fields),dst/"ablation_summary")
    print(f"Metrics recomputed from prediction files: {dst}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs")
    p.add_argument("--allow-incomplete",action="store_true")
    a=p.parse_args();recompute(a.out,a.allow_incomplete)
