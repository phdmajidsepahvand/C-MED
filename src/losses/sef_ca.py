import torch
import torch.nn.functional as F
def sef_ca(ze,zf,y,tau=.07,instance_only=False):
    a=F.normalize(ze,dim=-1)@F.normalize(zf,dim=-1).T/tau
    pos=torch.eye(len(y),dtype=torch.bool,device=y.device) if instance_only else y[:,None]==y[None,:]
    terms=[]
    for logits,mask in ((a,pos),(a.T,pos.T)):
        terms.append(-(logits.log_softmax(-1)*mask).sum(-1).div(mask.sum(-1)).mean())
    return sum(terms)/2
