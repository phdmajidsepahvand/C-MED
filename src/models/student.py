from torch import nn
from .eeg_encoder import EEGEncoder
class Student(nn.Module):
    def __init__(self,n_classes,encoder,baseline=False):
        super().__init__()
        d=encoder["embedding"];h=encoder["student_head_hidden"]
        self.eeg_encoder=EEGEncoder(**encoder)
        self.head=nn.Linear(d,n_classes) if baseline else nn.Sequential(nn.Linear(d,h),nn.LayerNorm(h),nn.GELU(),nn.Dropout(encoder.get("head_dropout",0.3)),nn.Linear(h,n_classes))
    def encode(self,x):return self.eeg_encoder(x)[1]
    def forward(self,x):return self.head(self.encode(x))
