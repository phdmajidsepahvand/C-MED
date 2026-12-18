import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from src.eval.outputs import predictions,CLASSES,save_table
from src.eval.confusion import aggregate_cm,draw_cm
from src.eval.roc import draw_roc
def figures(out):
    out=Path(out);dst=out/"figures";dst.mkdir(parents=True,exist_ok=True)
    d=predictions(out);cms={};aucs=[]
    for ds,g in d[d.Protocol=="primary"].groupby("Dataset"):
        classes=CLASSES[ds]
        for name,m in g.groupby("Model"):
            key=f"{ds}_{name}".replace(" ","_")
            mean,sd,raw=aggregate_cm(m,len(classes))
            draw_cm(mean,sd,classes,dst/f"cm_{key}.pdf")
            cms[key]={"class_order":classes,"mean":mean.tolist(),"sd":np.where(np.isfinite(sd),sd,None).tolist(),"raw":raw}
            save_table(pd.DataFrame(mean,index=classes,columns=classes).reset_index(names="True"),dst/f"cm_{key}",tex=False)
        for row in draw_roc(g,len(classes),dst/f"roc_{ds}.pdf"):aucs.append(dict(Dataset=ds,**row))
    (dst/"confusion_matrices.json").write_text(json.dumps(cms,indent=2,allow_nan=False))
    if aucs:save_table(pd.DataFrame(aucs),out/"tables"/"auc_per_run")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs");a=p.parse_args();figures(a.out)
