"""Create trial metadata using verified Experiment_id and presentation order.

The input mapping is deliberately explicit: video filenames alone do not prove
synchronization. Convert the official participant_ratings table into these
five columns with the recording-specific stimulus offset before running.
"""
import argparse
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument("--mapping",required=True);p.add_argument("--root",default="data/raw/deap");p.add_argument("--video-subdir",default="Face_video");p.add_argument("--out",default="data/raw/deap/trial_metadata.csv");a=p.parse_args()
    df=pd.read_csv(a.mapping);required={"subject_id","experiment_id","presentation_order","stimulus_id","video_stimulus_start_s"}
    if not required<=set(df):raise ValueError(f"Missing columns {required-set(df)}")
    df["trial_id"]=df.experiment_id.astype(int)
    if df.duplicated(["subject_id","trial_id"]).any():raise ValueError("Duplicate Experiment_id")
    root=Path(a.root);paths=[]
    for r in df.itertuples():
        s=int(r.subject_id);v=int(r.presentation_order)
        p=Path(a.video_subdir)/f"s{s:02d}"/f"s{s:02d}_trial_{v:02d}.avi"
        paths.append(str(p) if s<=22 and (root/p).is_file() else "")
    df["video_path"]=paths
    if df.loc[df.video_path!="","video_stimulus_start_s"].isna().any():raise ValueError("Video onset must be explicit")
    cols=["subject_id","trial_id","stimulus_id","video_path","video_stimulus_start_s"]
    for k in ("gender","invalid_eeg_windows","face_features"):
        if k in df:cols.append(k)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);df[cols].to_csv(a.out,index=False)
if __name__=="__main__":main()
