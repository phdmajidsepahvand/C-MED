"""Signal transforms. ICA is fitted strictly within the allowed training partition."""
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly,welch
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from fractions import Fraction

def bandpass(x,fs,band,order=4):
    return sosfiltfilt(butter(order,band,btype="bandpass",fs=fs,output="sos"),x,axis=0).astype("float32")

def resample(x,fs,target=128):
    ratio=Fraction(int(target),int(fs))
    return resample_poly(x,ratio.numerator,ratio.denominator,axis=0).astype("float32") if fs!=target else x.astype("float32",copy=False)

def window_plan(n_samples,fs,cfg):
    """Return original stimulus-relative times; center raw valid MAHNOB interval."""
    cut=0
    if cfg["dataset"]=="MAHNOB-HCI":
        center=round(cfg["center_seconds"]*fs)
        if n_samples<center: return []
        cut=(n_samples-center)//2
        n_samples=center
    margin=round(cfg["margin_seconds"]*fs)
    w=round(cfg["window_seconds"]*fs); step=round(cfg["stride_seconds"]*fs)
    return [(cut+s)/fs for s in range(margin,n_samples-margin-w+1,step)]

def extract_at(x,seconds,fs=128,w=256):
    starts=np.rint(np.asarray(seconds)*fs).astype(int)
    if np.any(starts<0) or np.any(starts+w>len(x)): raise ValueError("Window extends past EEG bounds")
    return np.stack([x[s:s+w] for s in starts]).astype("float32") if len(starts) else np.empty((0,w,x.shape[-1]),np.float32)

class FoldICA:
    def __init__(self,cfg):
        self.cfg=cfg
        self.model=None;self.excluded=[]
    def fit(self,arrays,explicit=None):
        if not self.cfg["enabled"]:return self
        # Input arrays belong only to training trials; subsample evenly across trials.
        rng=np.random.default_rng(self.cfg["seed"])
        per=max(32,self.cfg["max_fit_samples"]//len(arrays))
        x=np.concatenate([a[rng.choice(len(a),min(per,len(a)),replace=False)] for a in arrays]).astype("float64")
        self.model=FastICA(n_components=32,whiten="unit-variance",random_state=self.cfg["seed"],max_iter=self.cfg["max_iter"],tol=1e-4)
        src=self.model.fit_transform(x)
        if explicit is not None:
            self.excluded=sorted(set(map(int,explicit)))
        else:
            # Reconstructed, deterministic training-only ocular/muscular proxy. Replace
            # with the original recorded component decisions for exact replication.
            proxy=x[:,[0,1,16,17]].mean(1)
            cor=np.array([abs(np.corrcoef(src[:,k],proxy)[0,1]) for k in range(src.shape[1])])
            kur=np.abs(kurtosis(src,axis=0,fisher=True))
            score=np.maximum(np.nan_to_num(cor)/self.cfg["frontal_proxy_threshold"],np.nan_to_num(kur)/self.cfg["kurtosis_threshold"])
            self.excluded=[int(i) for i in np.argsort(score)[::-1] if score[i]>=1][:self.cfg["max_removed"]]
        if any(i<0 or i>=32 for i in self.excluded): raise ValueError("ICA component index out of bounds")
        return self
    def transform(self,x):
        if self.model is None:return x
        src=self.model.transform(x)
        src[:,self.excluded]=0
        return self.model.inverse_transform(src).astype("float32")

class MinMax:
    def __init__(self):self.lo=None;self.hi=None
    def update(self,x):
        if not np.isfinite(x).all():raise ValueError("Nonfinite input during scaler fit")
        if not len(x):return
        axes=tuple(range(x.ndim-1));lo=x.min(axis=axes);hi=x.max(axis=axes)
        self.lo=lo if self.lo is None else np.minimum(lo,self.lo)
        self.hi=hi if self.hi is None else np.maximum(hi,self.hi)
    def __call__(self,x):
        if self.lo is None:raise ValueError("Unfitted scaler")
        return np.clip((x-self.lo)/np.maximum(self.hi-self.lo,1e-8),0,1).astype("float32")

def psd_bands(x,fs=128):
    f,p=welch(x,fs=fs,nperseg=min(256,len(x)),axis=0)
    return np.stack([np.trapz(p[(f>=a)&(f<=b)],f[(f>=a)&(f<=b)],axis=0) for a,b in [(8,13),(13,30)]])
