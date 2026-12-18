from ..models.student import Student
from ..data.dataset import Windows
from ..data.splits import partition_indices
from ..utils.seed import seed_all
from .engine import train_model

def fit_student(cfg,split,df,root,seed,device,path,teacher=None,teacher_root=None,variant="full",labels=None,baseline=False):
    seed_all(seed)
    model=Student(len(cfg["classes"]),cfg["encoder"],baseline)
    if teacher is not None:model.eeg_encoder.load_state_dict(teacher.eeg_encoder.state_dict())
    tr=partition_indices(df,split,"train");va=partition_indices(df,split,"val")
    fmap=None
    if variant=="shuffle_face":
        from .train_teacher import mismatched_face_map
        paired=tr[df.iloc[tr].has_face.to_numpy(bool)]
        fmap=mismatched_face_map(df,paired,seed)
    train=Windows(root,df,tr,teacher_root,labels,face_map=fmap)
    val=Windows(root,df,va,teacher_root)
    return train_model(model,train,val,cfg,seed,device,path,"baseline" if baseline else "student",teacher,variant)
