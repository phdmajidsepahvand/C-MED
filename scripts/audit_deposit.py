"""Audit reviewer-deposit completeness. Never creates predictions or weights.

Checks presence and internally consistent outputs; cannot establish whether
artifacts originated from the experiments reported in the article. The
researchers must certify provenance separately.
"""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
import yaml
from src.utils.config import load_config
from src.eval.outputs import predictions
from src.data.splits import folds
from src.data.schema import KEYS

EXTERNAL=["ATCNet","BIOT","Deep4Net","EEGConformer","EEGITNet","EEGNet","EEGSimpleConv","LaBraM","DSTMNet"]
CORE=["Student","Teacher","EEG-only Baseline"]
COUNTS={"DEAP":(1280,70400,46867),"MAHNOB-HCI":(525,5617,5473)}

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def audit(out="outputs"):
    out=Path(out);issues=[];inventory=[];run_counts=[]
    try:df=predictions(out).query("Protocol == 'primary'").copy()
    except (ValueError,FileNotFoundError) as e:
        issues.append(str(e));df=pd.DataFrame()
    for c in ("deap","mahnob"):
        cfg=load_config(f"configs/{c}.yaml");ds=cfg["dataset"]
        for fold in folds(cfg):
            for seed in cfg["seeds"]:
                path=out/"checkpoints"/ds/"primary"/"Student"/f"fold_{fold.fold:02d}"/f"seed_{seed}.pt"
                if not path.is_file() or path.stat().st_size==0:issues.append(f"Missing Student checkpoint: {path}")
        for name in CORE+(EXTERNAL if ds=="MAHNOB-HCI" else []):
            expected={(f.fold,s) for f in folds(cfg) for s in cfg["seeds"]
                      if not (ds=="DEAP" and name=="Teacher" and f.fold==5)}
            g=df[(df.Dataset==ds)&(df.Model==name)] if not df.empty else pd.DataFrame()
            found=set(map(tuple,g[["Fold","Seed"]].drop_duplicates().to_numpy())) if not g.empty else set()
            run_counts.append({"dataset":ds,"model":name,"expected":len(expected),"found":len(found)})
            if found!=expected:issues.append(f"{ds}/{name}: missing={sorted(expected-found)} unexpected={sorted(found-expected)}")
        if not df.empty:
            g=df[(df.Dataset==ds)&(df.Model=="Student")]
            if not g.empty:
                u=g.drop_duplicates(KEYS)
                observed=(len(u.drop_duplicates(["Subject_ID","Trial_ID"])),len(u),int(u.has_face.sum()))
                if observed!=COUNTS[ds]:issues.append(f"{ds}: trial/window/paired counts {observed} differ from reported {COUNTS[ds]}")
    specs=yaml.safe_load(Path("configs/external_baselines.yaml").read_text())
    for name in ("BIOT","LaBraM","DSTMNet"):
        spec=specs.get(name,{})
        if not spec.get("factory"):issues.append(f"{name}: official adapter configuration absent")
        if name!="DSTMNet" and (not spec.get("weights") or not Path(spec["weights"]).is_file()):
            issues.append(f"{name}: compatible pretrained checkpoint not found")
    for folder in ("checkpoints","predictions","splits"):
        for p in sorted((out/folder).rglob("*")):
            if p.is_file() and p.name!=".gitkeep":
                inventory.append({"path":str(p.relative_to(out)),"bytes":p.stat().st_size,"sha256":digest(p)})
    rep={"structural_checks_pass":not issues,"issues":issues,"primary_run_counts":run_counts,
         "artifact_inventory":inventory,"provenance_note":"Structural checks do not certify original experimental provenance or a published DOI."}
    out.mkdir(parents=True,exist_ok=True)
    (out/"deposit_audit.json").write_text(json.dumps(rep,indent=2))
    print(f"Deposit audit: {len(issues)} issues, {len(inventory)} artifacts inventoried.")
    if issues:
        print("\n".join(issues))
    return not issues
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs")
    a=p.parse_args()
    raise SystemExit(0 if audit(a.out) else 1)
