from torch import nn
from .eeg_encoder import EEGEncoder
from .face_encoder import FaceEncoder
from .cross_attention import CrossAttention
from .bcmi import BCMI
class Teacher(nn.Module):
    def __init__(self,n_classes,encoder,variant="full"):
        super().__init__()
        d=encoder["embedding"];self.eeg_encoder=EEGEncoder(**encoder);self.face_encoder=FaceEncoder(**encoder)
        self.attention=CrossAttention(d,encoder["heads"]) if variant!="no_attention" else None
        self.bcmi=BCMI(d,encoder["rank"],self.attention is not None,variant!="no_bcmi")
        self.head=nn.Linear(d,n_classes)
    def forward(self,eeg,face,mask):
        et,ze=self.eeg_encoder(eeg);ft,zf=self.face_encoder(face,mask)
        za=self.attention(et,ft,mask).mean(1) if self.attention is not None else None
        z=self.bcmi(za,ze,zf)
        return self.head(z),ze,zf
