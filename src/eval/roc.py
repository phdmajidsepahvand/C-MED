import numpy as np
from sklearn.metrics import roc_curve,auc
from .metrics import check_probabilities
def macro_roc(g,k,grid=None):
    if grid is None:grid=np.linspace(0,1,1001)
    p=check_probabilities(g,k);y=g.y_true.to_numpy()
    curves=[];aucs=[]
    for c in range(k):
        true=y==c
        if true.all() or not true.any():raise ValueError(f"ROC requires positives and negatives for class {c}")
        f,t,_=roc_curve(true,p[:,c]);curves.append(np.interp(grid,f,t));aucs.append(auc(f,t))
    return grid,np.mean(curves,axis=0),float(np.mean(aucs))
def draw_roc(df,k,path):
    import matplotlib.pyplot as plt
    rows=[];fig,ax=plt.subplots(figsize=(7,5))
    for model,g in df.groupby("Model"):
        curves=[];areas=[]
        for (fold,seed),r in g.groupby(["Fold","Seed"]):
            f,t,a=macro_roc(r,k);curves.append(t);areas.append(a);rows.append({"Model":model,"Fold":fold,"Seed":seed,"auc":a})
        a=np.array(curves);avg=a.mean(0);std=a.std(0,ddof=1) if len(a)>1 else np.zeros_like(avg)
        sd_area=np.std(areas,ddof=1) if len(areas)>1 else np.nan
        ax.plot(f,avg,label=f"{model} (AUC {np.mean(areas):.3f}"+(f" ± {sd_area:.3f}" if np.isfinite(sd_area) else "")+")")
        ax.fill_between(f,np.clip(avg-std,0,1),np.clip(avg+std,0,1),alpha=.12)
    ax.plot([0,1],[0,1],"k--",label="Chance");ax.set(xlim=(0,1),ylim=(0,1),xlabel="False positive rate",ylabel="True positive rate")
    ax.legend(fontsize=7);fig.tight_layout();fig.savefig(path,dpi=240);plt.close(fig)
    return rows
