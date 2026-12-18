"""Strict adapter for a verified already-adapted Braindecode checkpoint.

No silent random initialization of foundation encoder layers is allowed.
Use a model-specific factory instead when original pretrained checkpoints need
channel/token adaptation. The exact mapping must be archived with the checkpoint.
"""
from pathlib import Path
import inspect
import torch

def adapted_braindecode(*,n_chans,n_times,n_outputs,sfreq,channel_names,weights,architecture,head_prefixes,state_prefix="",**kwargs):
    from braindecode import models
    klass=getattr(models,architecture)
    info=inspect.signature(klass).parameters
    args={"n_chans":n_chans,"n_times":n_times,"n_outputs":n_outputs,"sfreq":sfreq,**kwargs}
    net=klass(**{k:v for k,v in args.items() if k in info})
    if not weights:raise FileNotFoundError("Pretrained adapted model required")
    ck=torch.load(Path(weights),map_location="cpu",weights_only=True)
    ck=ck.get("state_dict",ck.get("model",ck))
    state={k.removeprefix(state_prefix):v for k,v in ck.items() if isinstance(v,torch.Tensor)}
    is_head=lambda k:any(k.startswith(p) for p in head_prefixes)
    expected=net.state_dict();loaded={}
    for k,v in expected.items():
        if is_head(k):continue
        if k not in state or state[k].shape!=v.shape:raise ValueError(f"Unmatched pretrained backbone tensor: {k}")
        loaded[k]=state[k]
    missing,unexpected=net.load_state_dict(loaded,strict=False)
    if any(not is_head(k) for k in missing) or unexpected or not loaded:raise ValueError("Incomplete pretrained backbone load")
    return net
