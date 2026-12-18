from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Split:
    fold:int
    train:tuple
    val:tuple
    test:tuple
    stimuli:tuple|None=None # (train, val, test) sets; None for primary
    def check(self):
        groups=list(map(set,(self.train,self.val,self.test)))
        assert all(groups),"Empty partition"
        assert not any(groups[i]&groups[j] for i,j in [(0,1),(0,2),(1,2)]),"Subject overlap"
        if self.stimuli:
            a,b,c=map(set,self.stimuli)
            assert a and b and c and not(a&b or a&c or b&c)
        return self

def folds(cfg):
    groups=cfg["subject_groups"]; flat=sum(groups,[])
    assert len(set(flat))==len(flat)==cfg["expected_subjects"]
    return [Split(i+1,tuple(sorted(s for j,g in enumerate(groups) if j not in (i,(i-1)%5) for s in g)),tuple(groups[(i-1)%5]),tuple(groups[i])).check() for i in range(5)]

def teacher_split(cfg,split,paired_subjects):
    paired=set(paired_subjects)
    tr=set(split.train)&paired; va=set(split.val)&paired; te=set(split.test)&paired
    if not va:
        predefined=cfg.get("teacher_internal_validation",{}).get(split.fold,[]) if len(split.test)>1 else []
        fallback=set(predefined) if predefined else set(sorted(tr)[-min(3,len(tr)-1):]) if len(tr)>1 else set()
        if not fallback<=tr: raise ValueError("Teacher internal validation not a subset of training")
        tr-=fallback;va=fallback
    if not tr or not va: raise ValueError("Teacher requires paired training and validation subjects")
    assert not (tr&va or tr&te or va&te)
    # Teacher may have no paired test subjects; training still runs.
    return Split(split.fold,tuple(sorted(tr)),tuple(sorted(va)),tuple(sorted(te)),split.stimuli)

def loso(cfg):
    ids=sorted(sum(cfg["subject_groups"],[]))
    for k,s in enumerate(ids):
        remaining=[i for i in ids if i!=s]
        # Fixed cyclic held-in validation; change only with recorded original schedule.
        val=(remaining[k%len(remaining)],remaining[(k+1)%len(remaining)])
        yield Split(k+1,tuple(i for i in remaining if i not in val),val,(s,)).check()

def stimulus_split(split,stimuli,seed=13):
    all_stim=np.array(sorted(set(stimuli)),dtype=str)
    if len(all_stim)<5: raise ValueError("Need five or more distinct stimulus IDs")
    groups=np.array_split(np.random.default_rng(seed).permutation(all_stim),5)
    i=(split.fold-1)%5; j=(i-1)%5
    return Split(split.fold,split.train,split.val,split.test,(tuple(s for k,g in enumerate(groups) if k not in (i,j) for s in g),tuple(groups[j]),tuple(groups[i]))).check()

def partition_indices(df,split,part):
    k={"train":0,"val":1,"test":2}[part]
    mask=df.Subject_ID.isin(getattr(split,part))
    if split.stimuli: mask &= df.Stimulus_ID.astype(str).isin(split.stimuli[k])
    return np.flatnonzero(mask.to_numpy())
