import pandas as pd
from ..data.splits import loso
def subject_results(df):
    d=df.copy();d["correct"]=(d.y_true==d.y_pred).astype(float)*100
    per=d.groupby(["Dataset","Protocol","Model","Subject_ID","Seed"]).correct.mean().reset_index(name="accuracy")
    return per.groupby(["Dataset","Protocol","Model","Subject_ID"]).accuracy.mean().reset_index()
