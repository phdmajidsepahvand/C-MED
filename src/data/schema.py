from dataclasses import dataclass
import numpy as np
from pathlib import Path
import pandas as pd

CHANNELS="Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz Fp2 AF4 Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2".split()
KEYS=["Subject_ID","Trial_ID","Window_ID"]
RUN_KEYS=["Dataset","Protocol","Model","Fold","Seed"]
@dataclass
class Trial:
    subject:int
    trial:str
    stimulus:str
    label:int
    eeg:np.ndarray # samples x 32, stimulus-aligned
    fs:int
    video:Path|None=None
    video_start:float|None=None # seconds in video corresponding to EEG[0]
    gender:str=""
    # externally audited invalid EEG window indices (zero-based)
    invalid_windows:tuple=()
    # Optional per-window 10x650 face features and 10 frame validity flags
    feature_file:Path|None=None

def channel_order(names):
    names=[str(n).strip().lower() for n in names]
    if len(set(names)) != len(names): raise ValueError("Duplicate EEG channel names")
    missing=set(n.lower() for n in CHANNELS)-set(names)
    if missing: raise ValueError(f"Missing EEG channels: {sorted(missing)}")
    return [names.index(n.lower()) for n in CHANNELS]

def read_metadata(path,required=True):
    p=Path(path)
    if not p.exists():
        if required: raise FileNotFoundError(f"Trial metadata is required: {p}")
        return pd.DataFrame()
    df=pd.read_csv(p,dtype={"trial_id":str,"stimulus_id":str})
    for c in ("subject_id","trial_id"):
        if c not in df: raise ValueError(f"{p} missing {c}")
    if df.duplicated(["subject_id","trial_id"]).any(): raise ValueError("Duplicate trial keys")
    return df.fillna("")

def resolve(root,p):
    return Path(root)/str(p) if p else None
def bad_windows(s):
    if not s: return ()
    return tuple(int(i) for i in str(s).replace(";",",").split(",") if i.strip())
