import argparse
from pathlib import Path
import numpy as np
from scipy.signal import spectrogram
from src.utils.config import load_config
from src.preprocessing.pipeline import read_prepared,fit_fold
from src.preprocessing.eeg import psd_bands
from src.data.splits import folds
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/mahnob.yaml");p.add_argument("--fold",type=int,default=1);p.add_argument("--subject",type=int,required=True);p.add_argument("--trial",required=True);p.add_argument("--out",default="outputs");a=p.parse_args()
    import matplotlib.pyplot as plt,joblib
    c=load_config(a.config);root,df=read_prepared(c)
    g=df[(df.Subject_ID==a.subject)&(df.Trial_ID==str(a.trial))]
    if g.empty:raise ValueError("Trial not found in prepared data")
    f=fit_fold(c,folds(c)[a.fold-1]);ica=joblib.load(f/"transforms.joblib")["ica"]
    x=np.load(root/"trials"/f"{g.trial_file.iloc[0]}_eeg.npy")
    fs=int(g.fs.iloc[0]);y=ica.transform(x);t=np.arange(len(x))/fs
    dst=Path(a.out)/"figures";dst.mkdir(parents=True,exist_ok=True)
    for name,sig in [("before_ica",x),("after_ica",y)]:
        fig,ax=plt.subplots(2,1,figsize=(10,6));ax[0].plot(t,sig[:,:5]);ax[0].set(xlabel="Time (s)",ylabel="EEG amplitude")
        fr,tt,sp=spectrogram(sig[:,0],fs=fs,nperseg=min(fs,len(sig)));im=ax[1].pcolormesh(tt,fr,10*np.log10(sp+1e-20),shading="auto");ax[1].set(xlabel="Time (s)",ylabel="Frequency (Hz)",ylim=(0,45));fig.colorbar(im,ax=ax[1],label="dB");fig.tight_layout();fig.savefig(dst/f"{c['dataset']}_{a.subject}_{a.trial}_{name}.pdf");plt.close(fig)
        np.save(dst/f"{c['dataset']}_{a.subject}_{a.trial}_{name}_psd.npy",psd_bands(sig,fs))
if __name__=="__main__":main()
