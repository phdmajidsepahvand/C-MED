import torch
from torch import nn
class CrossAttention(nn.Module):
    """256 EEG queries, 10 facial keys, eight 32-dimensional heads."""
    def __init__(self,d=256,heads=8):
        super().__init__();self.heads=heads;self.d_head=d//heads
        if d%heads:raise ValueError("Embedding not divisible by attention heads")
        self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.out=nn.Linear(d,d)
    def forward(self,eeg,face,valid):
        b,t,d=eeg.shape;f=face.shape[1];h=self.heads;k=self.d_head
        q=self.q(eeg).reshape(b,t,h,k).transpose(1,2)
        key=self.k(face).reshape(b,f,h,k).transpose(1,2)
        v=self.v(face).reshape(b,f,h,k).transpose(1,2)
        scores=(q@key.transpose(-2,-1))/(k**.5)
        scores=scores.masked_fill(~valid[:,None,None,:],float("-inf"))
        return self.out((scores.softmax(-1)@v).transpose(1,2).reshape(b,t,d))
