import argparse
from src.utils.config import load_config
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--device",default="cuda");p.add_argument("--out",default="outputs");p.add_argument("--folds",nargs="+",type=int);p.add_argument("--seeds",nargs="+",type=int);a=p.parse_args()
    from src.eval.cross_dataset import evaluate
    d=load_config("configs/deap.yaml");m=load_config("configs/mahnob.yaml")
    for s,t in [(d,d),(m,m),(d,m),(m,d)]:evaluate(s,t,a.out,a.device,a.folds,a.seeds)
