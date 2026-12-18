import torch
from torch import nn
class FaceEncoder(nn.Module):
    def __init__(self,face_features=650,embedding=256,head_dropout=0.3,**_):
        super().__init__()
        self.scorer=nn.Linear(face_features,1,bias=False)
        self.pool_mlp=nn.Sequential(nn.Linear(face_features,embedding),nn.LayerNorm(embedding),nn.GELU(),nn.Dropout(head_dropout),nn.Linear(embedding,embedding))
        self.frame_projection=nn.Linear(face_features,embedding)
    def forward(self,x,valid):
        if not valid.any(1).all():raise ValueError("Face encoder cannot receive a window without valid frames")
        score=self.scorer(x).squeeze(-1).masked_fill(~valid,float("-inf"))
        w=torch.softmax(score,dim=1)
        return self.frame_projection(x),self.pool_mlp((x*w[:,:,None]).sum(1))
