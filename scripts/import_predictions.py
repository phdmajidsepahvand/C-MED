"""Import *existing*, real per-sample predictions under the canonical layout.
No probabilities, labels or predictions are reconstructed from summary values."""
import argparse
from pathlib import Path
from src.eval.metrics import read_predictions,check_probabilities
from src.data.schema import RUN_KEYS
def main():
    p=argparse.ArgumentParser();p.add_argument("--file",required=True);p.add_argument("--out",default="outputs");a=p.parse_args()
    df=read_predictions(a.file)
    if "n_classes" not in df:raise ValueError("n_classes required")
    for key,g in df.groupby(RUN_KEYS):
        ds,protocol,model,fold,seed=key
        if any("/" in str(x) or ".." in str(x) for x in (ds,protocol,model)):raise ValueError("Unsafe group name")
        check_probabilities(g,int(g.n_classes.iloc[0]))
        f=Path(a.out)/"predictions"/ds/protocol/model/f"fold_{fold:02d}"/f"seed_{seed}.csv"
        if f.exists():raise FileExistsError(f)
        f.parent.mkdir(parents=True,exist_ok=True);g.to_csv(f,index=False)
if __name__=="__main__":main()
