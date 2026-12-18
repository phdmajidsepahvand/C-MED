import numpy as np
def degradation(condition,seed=13):
    import torch
    rng=np.random.default_rng(seed)
    def apply(x):
        if condition=="clean":return x
        if condition.startswith("snr_"):
            snr=float(condition.split("_")[1]);noise=torch.from_numpy(rng.standard_normal(tuple(x.shape)).astype("float32")).to(x.device)
            signal_power=x.square().mean((1,2),keepdim=True);noise_power=noise.square().mean((1,2),keepdim=True)
            return x+noise*(signal_power/(noise_power.clamp_min(1e-12)*10**(snr/10))).sqrt()
        if condition.startswith("dropout_"):
            k=round(x.shape[2]*float(condition.split("_")[1])/100);out=x.clone()
            for i in range(len(x)):out[i,:,rng.choice(x.shape[2],k,replace=False)]=0
            return out
        if condition.startswith("jitter_"):
            maxshift=round(float(condition.split("_")[1])*128/1000);out=torch.zeros_like(x)
            for i in range(len(x)):
                shift=int(rng.integers(-maxshift,maxshift+1))
                if shift>0:out[i,shift:]=x[i,:-shift]
                elif shift<0:out[i,:shift]=x[i,-shift:]
                else:out[i]=x[i]
            return out
        raise ValueError(condition)
    return apply
CONDITIONS=["clean","snr_10","snr_0","dropout_25","dropout_50","jitter_100","jitter_300"]
