import json
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Sampler
class FoldArrays:
    def __init__(self,root):
        meta=json.loads((root/"DONE.json").read_text())
        base=root.parent.parent
        self.eeg=np.load(base/meta["eeg"],mmap_mode="r")
        self.face=np.load(base/meta["face"],mmap_mode="r")
        self.frame=np.load(base/meta["mask"],mmap_mode="r")
        with np.load(root/"scale.npz") as z:
            self.elo=z["elo"];self.ehi=z["ehi"];self.flo=z["flo"];self.fhi=z["fhi"]
    def get_eeg(self,i):return np.clip((self.eeg[i]-self.elo)/np.maximum(self.ehi-self.elo,1e-8),0,1).astype("float32")
    def get_face(self,i):
        m=self.frame[i].copy()
        f=np.clip((self.face[i]-self.flo)/np.maximum(self.fhi-self.flo,1e-8),0,1).astype("float32");f[~m]=0
        return f,m
class Windows(Dataset):
    def __init__(self,root,df,indices,teacher_root=None,labels=None,face_map=None):
        self.df=df; self.ids=np.asarray(indices,dtype=int)
        self.student=FoldArrays(root)
        self.teacher=FoldArrays(teacher_root) if teacher_root and teacher_root!=root else self.student
        self.labels=df.y_true.to_numpy() if labels is None else labels
        self.has_face=df.has_face.to_numpy(bool)
        self.face_map=face_map
    def __len__(self):return len(self.ids)
    def __getitem__(self,k):
        i=int(self.ids[k]);j=int(self.face_map.get(i,i)) if self.face_map is not None else i
        f,m=self.teacher.get_face(j);e=self.student.get_eeg(i)
        te=self.teacher.get_eeg(i) if self.teacher is not self.student else e
        return {"eeg":torch.from_numpy(e),"teacher_eeg":torch.from_numpy(te),"face":torch.from_numpy(f),"frame_mask":torch.from_numpy(m),"has_face":bool(self.has_face[i] and self.has_face[j]),"y":int(self.labels[i]),"index":i}
class BalancedBatchSampler(Sampler):
    """Class-balanced batches, with class counts differing by at most one."""
    def __init__(self,labels,batch_size,seed):
        self.labels=np.asarray(labels);self.batch_size=batch_size;self.seed=seed
        self.classes=np.unique(labels)
        self.pools={c:np.flatnonzero(self.labels==c) for c in self.classes}
        if len(self.classes)>batch_size:raise ValueError("Batch size smaller than number of classes")
    def __len__(self):return (len(self.labels)+self.batch_size-1)//self.batch_size
    def __iter__(self):
        rng=np.random.default_rng(self.seed);k=len(self.classes)
        for _ in range(len(self)):
            order=rng.permutation(self.classes);q,r=divmod(self.batch_size,k)
            batch=np.concatenate([rng.choice(self.pools[c],q+(i<r),replace=len(self.pools[c])<q+(i<r)) for i,c in enumerate(order)])
            yield rng.permutation(batch).tolist()
def loader(ds,cfg,seed,train=False,balanced=False):
    g=torch.Generator().manual_seed(seed)
    options=dict(generator=g,num_workers=cfg["training"]["workers"],pin_memory=torch.cuda.is_available())
    if train and balanced:
        return DataLoader(ds,batch_sampler=BalancedBatchSampler(ds.labels[ds.ids],cfg["training"]["batch_size"],seed),**options)
    return DataLoader(ds,batch_size=cfg["training"]["batch_size"],shuffle=train,**options)
