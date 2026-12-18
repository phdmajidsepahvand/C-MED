from pathlib import Path
import torch
def save_checkpoint(path,model,meta):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":model.state_dict(),"meta":meta},path)
def load_checkpoint(path,model,device):
    obj=torch.load(path,map_location=device,weights_only=True)
    model.load_state_dict(obj["state_dict"],strict=True)
    return obj["meta"]
