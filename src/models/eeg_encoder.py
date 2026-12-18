import torch
from torch import nn
class EEGEncoder(nn.Module):
    """Time-series input [B,256,32]; preserve temporal tokens."""
    def __init__(self,hidden=256,kernel_size=7,layers=3,embedding=256,encoder_dropout=0.2,**_):
        super().__init__()
        blocks=[]
        for i in range(layers):
            blocks += [nn.Conv1d(32 if i==0 else hidden,hidden,kernel_size,padding=kernel_size//2),nn.BatchNorm1d(hidden),nn.GELU(),nn.Dropout(encoder_dropout)]
        self.conv=nn.Sequential(*blocks);self.projection=nn.Linear(hidden,embedding)
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=32:raise ValueError("EEG must be [B,T,32]")
        tokens=self.projection(self.conv(x.transpose(1,2)).transpose(1,2))
        return tokens,tokens.mean(1)
