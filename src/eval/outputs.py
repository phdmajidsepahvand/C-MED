from pathlib import Path
import pandas as pd,numpy as np
from ..data.schema import KEYS,RUN_KEYS
from .metrics import read_predictions,metric_rows,matched_predictions
CLASSES={"DEAP":["HVHA","HVLA","LVHA","LVLA"],"MAHNOB-HCI":["Disgust","Amusement","Joy","Fear","Sadness","Neutral"]}
def predictions(out):
    files=sorted((Path(out)/"predictions").rglob("*.csv"))
    if not files:raise FileNotFoundError("No empirical predictions. Train first or import verified per-window prediction files.")
    df=pd.concat([read_predictions(p) for p in files],ignore_index=True)
    if df.duplicated(RUN_KEYS+KEYS).any():raise ValueError("Duplicate run/window keys across prediction files")
    return df
def save_table(df,path,tex=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path.with_suffix(".csv"),index=False)
    if tex:
        # Simple self-contained tabular writer (no optional pandas/Jinja dependency).
        mapping={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}","~":r"\textasciitilde{}","^":r"\textasciicircum{}"}
        def cell(x):
            if pd.isna(x):return "--"
            if isinstance(x,(float,np.floating)):return f"{x:.3f}"
            return "".join(mapping.get(c,c) for c in str(x))
        lines=[r"\begin{tabular}{"+"l"*len(df.columns)+"}",r"\hline",
               " & ".join(cell(c) for c in df.columns)+r" \\",r"\hline"]
        lines += [" & ".join(cell(x) for x in row)+r" \\" for row in df.itertuples(index=False,name=None)]
        lines += [r"\hline",r"\end{tabular}"]
        path.with_suffix(".tex").write_text("\n".join(lines)+"\n")
def aggregate(rows,metrics=None):
    if rows.empty:return rows
    metrics=metrics or ["accuracy","macro_f1","macro_recall","macro_precision"]
    keys=["Dataset","Protocol","Model"];out=[]
    for key,g in rows.groupby(keys):
        d=dict(zip(keys,key));d["runs"]=len(g)
        for col in metrics:
            x=g[col].dropna() if col in g else []
            if len(x):
                d[f"{col}_mean"]=np.mean(x);d[f"{col}_sd"]=np.std(x,ddof=1) if len(x)>1 else np.nan
        out.append(d)
    return pd.DataFrame(out)
