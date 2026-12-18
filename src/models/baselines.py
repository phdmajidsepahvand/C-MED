"""Use independent published-model libraries, not names attached to substitute nets."""
import importlib,inspect
from pathlib import Path
import torch
from torch import nn
from ..data.schema import CHANNELS
NAMES=["ATCNet","BIOT","Deep4Net","EEGConformer","EEGITNet","EEGNet","EEGSimpleConv","LaBraM","DSTMNet"]
FOUNDATIONS={"BIOT","LaBraM"}
def import_factory(name):
    mod,attr=name.split(":",1);return getattr(importlib.import_module(mod),attr)
class EEGAdapter(nn.Module):
    def __init__(self,module,layout="BCT"):
        super().__init__();self.network=module;self.layout=layout
    def forward(self,x):
        y=self.network(x.transpose(1,2) if self.layout=="BCT" else x)
        if not isinstance(y,torch.Tensor) or y.ndim!=2:raise ValueError("Baseline adapter must return [B,K] class logits")
        return y

def make_baseline(name,n_classes,overrides=None):
    spec=(overrides or {}).get(name,{})
    if name not in NAMES:raise ValueError(name)
    if name in FOUNDATIONS and not spec.get("weights"):raise FileNotFoundError(f"{name} requires authors' pretrained checkpoint and compatible factory in configs/external_baselines.yaml")
    if name=="DSTMNet" and not spec.get("factory"):raise ValueError("Set the DSTMNet factory to an adapter for the official UniEEG model")
    args=dict(n_chans=32,n_outputs=n_classes,n_times=256,sfreq=128)
    if spec.get("factory"):
        module=import_factory(spec["factory"])(**args,channel_names=CHANNELS,weights=spec.get("weights"),**spec.get("kwargs",{}))
    else:
        if name in FOUNDATIONS:raise ValueError(f"{name}: use a factory that handles the exact pretrained checkpoint and replaces only the classifier")
        from braindecode import models
        cls=getattr(models,"EEGNet" if name=="EEGNet" else name,None)
        if cls is None and name=="EEGNet":cls=getattr(models,"EEGNetv4")
        if cls is None:raise ImportError(f"Installed Braindecode lacks {name}")
        # Some temporal pooling defaults target longer windows. Override in YAML if needed.
        defaults={"Deep4Net":{"final_conv_length":"auto","pool_time_length":2,"pool_time_stride":2},"EEGConformer":{"final_fc_length":"auto"}}
        args.update(defaults.get(name,{}));args.update(spec.get("kwargs",{}))
        parameters=inspect.signature(cls).parameters
        module=cls(**{k:v for k,v in args.items() if k in parameters})
    return EEGAdapter(module,spec.get("layout","BCT"))
