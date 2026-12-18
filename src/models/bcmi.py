from torch import nn
import torch
class BCMI(nn.Module):
    def __init__(self,d=256,rank=32,use_attention=True,use_bilinear=True):
        super().__init__();self.att=use_attention;self.bil=use_bilinear
        if not(self.att or self.bil):raise ValueError("At least one fusion branch required")
        if self.bil:self.U=nn.Linear(d,rank);self.V=nn.Linear(d,rank)
        dims=(d if self.att else 0)+(rank if self.bil else 0)
        self.fuse=nn.Sequential(nn.Linear(dims,d),nn.LayerNorm(d),nn.GELU())
    def forward(self,attention,eeg,face):
        parts=[]
        if self.att:parts.append(attention)
        if self.bil:parts.append(self.U(eeg)*self.V(face))
        return self.fuse(torch.cat(parts,dim=-1))
    def penalty(self):
        return self.U.weight.square().sum()+self.V.weight.square().sum() if self.bil else next(self.parameters()).new_zeros(())
