"""Load licensed DEAP Python-preprocessed archives. Don't unpickle untrusted files."""
from pathlib import Path
import pickle
import numpy as np
from .schema import Trial, read_metadata,resolve,bad_windows

def label_quadrant(valence,arousal,threshold=5):
    return (0 if valence>=threshold else 2)+(0 if arousal>=threshold else 1)

def iter_trials(cfg):
    raw=Path(cfg["raw_dir"])
    meta=read_metadata(cfg["manifest"],required=False)
    md={(int(r.subject_id),str(r.trial_id)):r._asdict() for r in meta.itertuples(index=False)}
    paths=sorted(raw.rglob("s[0-9][0-9].dat"))
    if not paths: raise FileNotFoundError(f"Extract DEAP data_preprocessed_python/sXX.dat beneath {raw}")
    if len(paths)!=cfg["expected_subjects"]: raise ValueError(f"Expected {cfg['expected_subjects']} unique DEAP subjects; found {len(paths)}")
    for p in paths:
        sid=int(p.stem[1:])
        with p.open("rb") as f: obj=pickle.load(f,encoding="latin1")
        X,y=np.asarray(obj["data"]),np.asarray(obj["labels"])
        if X.shape!=(40,40,8064) or y.shape[0]!=40: raise ValueError(f"Unexpected DEAP shape in {p}: {X.shape}")
        for i in range(40):
            tid=str(i+1); m=md.get((sid,tid),{})
            # Metadata trial_id is EEG Experiment_id, not chronological video trial.
            signal=X[i,:32,384:].T.astype("float32")
            video=resolve(raw,m.get("video_path",""))
            offset=m.get("video_stimulus_start_s","")
            if video and offset=="": raise ValueError(f"Missing aligned video start for {sid}/{tid}")
            if sid not in cfg["video_subjects"] and (video or m.get("face_features")):
                raise ValueError(f"Unexpected video-annotated DEAP subject {sid}")
            yield Trial(sid,tid,str(m.get("stimulus_id") or tid),label_quadrant(*y[i,:2],cfg["rating_threshold"]),signal,128,video,float(offset) if offset!="" else None,str(m.get("gender","")),bad_windows(m.get("invalid_eeg_windows","")),resolve(raw,m.get("face_features","")))
