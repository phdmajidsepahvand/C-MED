import argparse
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",default="outputs");a=p.parse_args()
    d=Path(a.out)/"tables"
    expected=pd.read_csv("reference/reported_primary_metrics.csv")
    observed=pd.read_csv(d/"main_performance.csv")
    x=expected.merge(observed[["Dataset","Model","accuracy_mean","accuracy_sd","runs"]],on=["Dataset","Model"],how="left")
    x["difference_pp"]=x.accuracy_mean-x.Accuracy_mean
    x.to_csv(d/"reference_comparison.csv",index=False);print(x.to_string(index=False))
if __name__=="__main__":main()
