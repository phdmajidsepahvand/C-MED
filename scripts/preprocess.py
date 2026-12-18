import argparse
from src.utils.config import load_config
from src.preprocessing.pipeline import prepare
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--device",default="cpu");p.add_argument("--eeg-only",action="store_true");a=p.parse_args()
    prepare(load_config(a.config),a.device,a.eeg_only)
