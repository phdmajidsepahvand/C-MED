from pathlib import Path
import copy
import yaml

def merge(a,b):
    a=copy.deepcopy(a)
    for k,v in b.items():
        a[k]=merge(a[k],v) if isinstance(v,dict) and isinstance(a.get(k),dict) else copy.deepcopy(v)
    return a

def load_config(path):
    path=Path(path)
    c=yaml.safe_load(path.read_text())
    base=c.pop("extends",None)
    return merge(load_config(path.parent/base),c) if base else c
