"""Read MAHNOB-HCI valid EEG intervals using audited session metadata."""
from pathlib import Path
import numpy as np
from .schema import Trial, CHANNELS,channel_order,read_metadata,resolve,bad_windows

def load_eeg(path,names_file=None):
    if path.suffix==".npy":
        if names_file is None: raise ValueError("NPY EEG requires channel_names_file (one name per line)")
        names=names_file.read_text().split(); a=np.load(path,allow_pickle=False)
        if a.ndim!=2 or a.shape[1]!=len(names): raise ValueError("Expected NPY shape samples x channels")
        return a[:,channel_order(names)],None
    import mne
    raw=mne.io.read_raw_bdf(path,preload=True,verbose="ERROR") if path.suffix.lower()==".bdf" else mne.io.read_raw_edf(path,preload=True,verbose="ERROR")
    return raw.get_data(picks=channel_order(raw.ch_names)).T,float(raw.info["sfreq"])

def iter_trials(cfg):
    root=Path(cfg["raw_dir"]); df=read_metadata(cfg["manifest"])
    required={"eeg_path","valid_start_s","valid_end_s","stimulus_id","emotion"}
    if not required<=set(df): raise ValueError(f"MAHNOB metadata missing {required-set(df)}")
    if len(set(df.subject_id))!=cfg["expected_subjects"]: raise ValueError("Unexpected MAHNOB participant count; supply verified 27-subject ID mapping")
    for r in df.to_dict("records"):
        sid=int(r["subject_id"]); tid=str(r["trial_id"])
        if str(r.get("exclude_reason","")).strip():
            yield {"subject":sid,"trial":tid,"reason":str(r["exclude_reason"])}
            continue
        if r["emotion"] not in cfg["classes"]: raise ValueError(f"Unknown emotion {r['emotion']} for {sid}/{tid}")
        eeg,fs=load_eeg(resolve(root,r["eeg_path"]),resolve(root,r.get("channel_names_file","")))
        fs=fs or float(r.get("sample_rate") or cfg["raw_sample_rate"])
        if fs!=cfg["raw_sample_rate"]: raise ValueError(f"Unexpected raw rate: {fs}")
        lo,hi=round(float(r["valid_start_s"])*fs),round(float(r["valid_end_s"])*fs)
        if lo<0 or hi>len(eeg) or hi<=lo: raise ValueError(f"Invalid EEG interval {sid}/{tid}")
        video=resolve(root,r.get("video_path","")); offset=r.get("video_valid_start_s","")
        if video and offset=="": raise ValueError(f"Missing synchronized video offset {sid}/{tid}")
        yield Trial(sid,tid,str(r["stimulus_id"]),cfg["classes"].index(r["emotion"]),eeg[lo:hi].astype("float32"),int(fs),video,float(offset) if offset!="" else None,str(r.get("gender","")),bad_windows(r.get("invalid_eeg_windows","")),resolve(root,r.get("face_features","")))
