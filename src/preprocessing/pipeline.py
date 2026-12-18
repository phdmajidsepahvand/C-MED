"""Build stable sample IDs; fit independent fold-specific cleaning/statistics.

Prepared files contain unscaled trial signals and offline face features.
Only model training partitions are passed to the ICA/scalers.
"""
from pathlib import Path
import hashlib,json,joblib
import numpy as np,pandas as pd
from .eeg import bandpass,resample,window_plan,extract_at,FoldICA,MinMax
from .face import FaceExtractor,load_features
from ..data.deap_loader import iter_trials as deap_trials
from ..data.mahnob_loader import iter_trials as mahnob_trials
from ..data.splits import partition_indices
from ..utils.logger import write_json

def prepare(cfg,device="cpu",eeg_only=False):
    root=Path(cfg["processed_dir"]); root.mkdir(parents=True,exist_ok=True)
    if (root/"manifest.csv").exists():raise FileExistsError(f"Prepared data already exists at {root}; move it aside before rebuilding")
    (root/"trials").mkdir(exist_ok=True)
    rows=[];audit=[];face=None
    load=deap_trials if cfg["dataset"]=="DEAP" else mahnob_trials
    try:
        for t in load(cfg):
            if isinstance(t,dict):audit.append({**t,"valid_eeg":False,"n_initial":0,"n_eeg":0,"n_paired":0});continue
            base={"subject":t.subject,"trial":t.trial}
            starts=window_plan(len(t.eeg),t.fs,cfg)
            if not starts or not np.isfinite(t.eeg).all():
                audit.append({**base,"reason":"insufficient_duration" if not starts else "nonfinite_eeg","valid_eeg":False,"n_initial":0,"n_eeg":0,"n_paired":0});continue
            id_=f"t{len(audit):05d}"
            x=bandpass(t.eeg,t.fs,cfg["filter_band"],cfg["filter_order"]) if cfg["dataset"]=="MAHNOB-HCI" else t.eeg
            np.save(root/"trials"/f"{id_}_eeg.npy",x)
            n=len(starts)
            features=np.zeros((n,10,650),np.float32);mask=np.zeros((n,10),bool)
            if not eeg_only:
                if t.feature_file is not None:features,mask=load_features(t.feature_file,n)
                elif t.video is not None:
                    if face is None:face=FaceExtractor(device)
                    features,mask=face.windows(t.video,starts,t.video_start)
            np.savez_compressed(root/"trials"/f"{id_}_face.npz",features=features,frame_mask=mask)
            invalid=set(t.invalid_windows)
            if not invalid<=set(range(n)):raise ValueError(f"Bad window index {base}: {invalid}")
            kept=0;paired=0
            for i,start in enumerate(starts):
                if i in invalid:continue
                has_face=mask[i].sum()>=cfg["face_min_valid"]
                rows.append(dict(Subject_ID=t.subject,Trial_ID=t.trial,Window_ID=i,Stimulus_ID=t.stimulus,y_true=t.label,Class=cfg["classes"][t.label],start_s=start,fs=t.fs,trial_file=id_,has_face=int(has_face),gender=t.gender))
                kept+=1;paired+=int(has_face)
            audit.append({**base,"reason":"valid","valid_eeg":True,"n_initial":n,"n_eeg":kept,"n_paired":paired,"video_available":bool(t.video or t.feature_file),"label":t.label})
    finally:
        if face:face.close()
    df=pd.DataFrame(rows)
    if df.empty:raise ValueError("No valid EEG windows")
    if df.duplicated(["Subject_ID","Trial_ID","Window_ID"]).any():raise ValueError("Duplicate window keys")
    df.to_csv(root/"manifest.csv",index=False);pd.DataFrame(audit).to_csv(root/"trial_audit.csv",index=False)
    write_json(root/"preprocessing_config.json",cfg)
    print(f"{cfg['dataset']}: {len(df)} valid EEG windows, {df.has_face.sum()} valid paired windows")

def read_prepared(cfg):
    root=Path(cfg["processed_dir"]);df=pd.read_csv(root/"manifest.csv",dtype={"Trial_ID":str,"Stimulus_ID":str},keep_default_na=False)
    return root,df

def _fingerprint(root,cfg,idx,role,fold):
    h=hashlib.sha256()
    h.update((root/"manifest.csv").read_bytes());h.update((root/"preprocessing_config.json").read_bytes())
    # Detect signal/feature file replacement as well as a changed manifest.
    for p in sorted((root/"trials").iterdir()):
        st=p.stat();h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    h.update(json.dumps({"ica":cfg["ica"],"idx":idx.tolist(),"role":role,"fold":fold},sort_keys=True).encode())
    if cfg["ica"].get("exclusions_file"):h.update(Path(cfg["ica"]["exclusions_file"]).read_bytes())
    return h.hexdigest()[:20]

def fit_fold(cfg,split,role="student"):
    root,df=read_prepared(cfg)
    idx=partition_indices(df,split,"train")
    if role=="teacher":idx=idx[df.iloc[idx].has_face.to_numpy().astype(bool)]
    if not len(idx):raise ValueError(f"No {role} training windows")
    key=_fingerprint(root,cfg,idx,role,split.fold)
    dst=root/"fold_cache"/key;dst.mkdir(parents=True,exist_ok=True)
    if (dst/"DONE.json").exists():return dst
    train=df.iloc[idx]
    # Fit ICA only on training-trial records (and only eligible paired Teacher trials).
    arrays=[np.load(root/"trials"/f"{tid}_eeg.npy",mmap_mode="r") for tid in train.trial_file.unique()]
    explicit=None
    if cfg["ica"].get("exclusions_file"):
        exclusions=json.loads(Path(cfg["ica"]["exclusions_file"]).read_text())
        explicit=exclusions[f"{role}:{split.fold}"]
    ica=FoldICA(cfg["ica"]).fit(arrays,explicit)
    del arrays
    # Cache shared unscaled facial frames once (and DEAP EEG once). Train-only
    # scaling is applied lazily, so the 25 runs do not duplicate large arrays.
    shared=root/"shared"
    shared.mkdir(exist_ok=True)
    identity=_fingerprint(root,cfg,np.arange(len(df)),"shared",0)
    shared=shared/identity;shared.mkdir(exist_ok=True)
    n=len(df)
    if not (shared/"DONE.json").exists():
        face=np.lib.format.open_memmap(shared/"face.npy",mode="w+",dtype=np.float32,shape=(n,10,650))
        mask=np.lib.format.open_memmap(shared/"frame_mask.npy",mode="w+",dtype=np.bool_,shape=(n,10))
        eeg=np.lib.format.open_memmap(shared/"eeg.npy",mode="w+",dtype=np.float32,shape=(n,256,32)) if not cfg["ica"]["enabled"] and cfg["dataset"]=="DEAP" else None
        for tid,grp in df.groupby("trial_file",sort=False):
            ids=grp.index.to_numpy()
            with np.load(root/"trials"/f"{tid}_face.npz") as f:
                w=grp.Window_ID.to_numpy();face[ids]=f["features"][w];mask[ids]=f["frame_mask"][w]
            if eeg is not None:
                x=np.load(root/"trials"/f"{tid}_eeg.npy")
                eeg[ids]=extract_at(x,grp.start_s.to_numpy(),cfg["sample_rate"],256)
        face.flush();mask.flush()
        if eeg is not None:eeg.flush()
        write_json(shared/"DONE.json",{"key":identity})
    if (shared/"eeg.npy").exists():
        ep=shared/"eeg.npy"
    else:
        ep=dst/"eeg.npy"
        eeg=np.lib.format.open_memmap(ep,mode="w+",dtype=np.float32,shape=(n,256,32))
        for tid,grp in df.groupby("trial_file",sort=False):
            x=np.load(root/"trials"/f"{tid}_eeg.npy")
            x=resample(ica.transform(x),int(grp.fs.iloc[0]),cfg["sample_rate"])
            eeg[grp.index.to_numpy()]=extract_at(x,grp.start_s.to_numpy(),cfg["sample_rate"],256)
        eeg.flush()
    eeg=np.load(ep,mmap_mode="r");face=np.load(shared/"face.npy",mmap_mode="r");mask=np.load(shared/"frame_mask.npy",mmap_mode="r")
    es=MinMax();fs=MinMax()
    for chunk in np.array_split(idx,max(1,(len(idx)+255)//256)):
        es.update(eeg[chunk])
        valid=mask[chunk]&df.iloc[chunk].has_face.to_numpy(dtype=bool)[:,None]
        if valid.any():fs.update(face[chunk][valid])
    if role=="teacher" and fs.lo is None:raise ValueError("Teacher requires facial features on training subset")
    if fs.lo is None:fs.lo=np.zeros(650,np.float32);fs.hi=np.ones(650,np.float32)
    np.savez(dst/"scale.npz",elo=es.lo,ehi=es.hi,flo=fs.lo,fhi=fs.hi)
    joblib.dump({"ica":ica,"eeg_scaler":es,"face_scaler":fs},dst/"transforms.joblib")
    write_json(dst/"DONE.json",{"role":role,"fold":split.fold,"training_subjects":list(split.train),"train_windows":len(idx),"excluded_ica_components":ica.excluded,"key":key,"eeg":str(ep.relative_to(root)),"face":str((shared/"face.npy").relative_to(root)),"mask":str((shared/"frame_mask.npy").relative_to(root))})
    return dst
