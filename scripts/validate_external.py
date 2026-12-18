import argparse
from pathlib import Path
import yaml
def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/external_baselines.yaml");p.add_argument("--models",nargs="+");a=p.parse_args()
    import torch
    from src.models.baselines import NAMES,make_baseline
    specs=yaml.safe_load(Path(a.config).read_text());errors=[]
    for name in a.models or NAMES:
        try:
            net=make_baseline(name,6,specs).eval()
            with torch.no_grad():out=net(torch.randn(2,256,32))
            if out.shape!=(2,6):raise ValueError(f"Bad output shape {out.shape}")
            print(name,sum(p.numel() for p in net.parameters()),"OK")
        except Exception as e:errors.append(f"{name}: {type(e).__name__}: {e}")
    if errors:raise SystemExit("\n".join(errors))
if __name__=="__main__":main()
