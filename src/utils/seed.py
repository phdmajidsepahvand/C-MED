import os,random
import numpy as np
def seed_all(seed, torch_seed=True):
    random.seed(seed); np.random.seed(seed)
    if torch_seed:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True,warn_only=True)
