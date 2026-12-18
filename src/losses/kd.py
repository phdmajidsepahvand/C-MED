import torch
import torch.nn.functional as F
def kd_loss(student_logits,labels,mask,teacher_logits,alpha=.6,temperature=4.0):
    hard=F.cross_entropy(student_logits,labels)
    soft=hard.new_zeros(())
    if bool(mask.any()):
        if teacher_logits is None or teacher_logits.shape!=student_logits[mask].shape:raise ValueError("Teacher logits must correspond exactly to valid paired samples")
        soft=temperature**2*F.kl_div(F.log_softmax(student_logits[mask]/temperature,dim=-1),F.softmax(teacher_logits/temperature,dim=-1),reduction="batchmean")
    return (1-alpha)*hard+alpha*soft
