import numpy as np
from sklearn.metrics import confusion_matrix

def per_run_matrix(y,p,k):
    counts=confusion_matrix(y,p,labels=range(k))
    denominator=counts.sum(1)
    if np.any(denominator==0):raise ValueError("Cannot row-normalize a run with absent classes")
    return counts,100*counts/denominator[:,None]
def aggregate_cm(g,k):
    mats=[];raw=[]
    for (fold,seed),run in g.groupby(["Fold","Seed"]):
        c,n=per_run_matrix(run.y_true,run.y_pred,k);mats.append(n);raw.append({"fold":int(fold),"seed":int(seed),"counts":c.tolist()})
    arr=np.stack(mats)
    return arr.mean(0),arr.std(0,ddof=1) if len(arr)>1 else np.full(arr.shape[1:],np.nan),raw
def draw_cm(mean,sd,classes,path):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,5));ax.imshow(mean,cmap="Oranges",vmin=0,vmax=100)
    for i in range(len(classes)):
        for j in range(len(classes)):
            text=f"{mean[i,j]:.1f}"+(f"±{sd[i,j]:.1f}" if np.isfinite(sd[i,j]) else "")
            ax.text(j,i,text,ha="center",va="center",fontsize=8,color="white" if mean[i,j]>60 else "black")
    ax.set_xticks(range(len(classes)),classes,rotation=35,ha="right");ax.set_yticks(range(len(classes)),classes)
    ax.set_xlabel("Predicted class");ax.set_ylabel("True class");fig.tight_layout();fig.savefig(path,dpi=240);plt.close(fig)
