import unittest,importlib.util
AVAILABLE=importlib.util.find_spec("torch") is not None
@unittest.skipUnless(AVAILABLE,"PyTorch not installed")
class Models(unittest.TestCase):
    def test_forward_and_kd(self):
        import torch
        from src.models.teacher import Teacher
        from src.models.student import Student
        from src.losses.kd import kd_loss
        from src.losses.sef_ca import sef_ca
        from src.utils.config import load_config
        cfg=load_config("configs/deap.yaml")["encoder"]
        x=torch.randn(3,256,32);f=torch.randn(3,10,650);m=torch.ones(3,10,dtype=torch.bool);m[:,7:]=False
        y=torch.tensor([0,1,0]);student=Student(4,cfg);t=Teacher(4,cfg)
        tl,e,z=t(x[:2],f[:2],m[:2]);st=student(x)
        self.assertEqual(tuple(st.shape),(3,4));self.assertEqual(tuple(e.shape),(2,256))
        p=torch.tensor([True,True,False])
        loss=kd_loss(st,y,p,tl.detach())+sef_ca(e,z,y[:2]);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        zero=kd_loss(st,y,torch.zeros(3,dtype=torch.bool),None)
        self.assertTrue(torch.allclose(zero,.4*torch.nn.functional.cross_entropy(st,y)))
        for v in ("no_attention","no_bcmi"):
            self.assertEqual(tuple(Teacher(4,cfg,v)(x,f,m)[0].shape),(3,4))
    def test_balanced_batch(self):
        from src.data.dataset import BalancedBatchSampler
        import numpy as np
        y=np.array([0,0,0,0,0,1,1,2])
        for batch in BalancedBatchSampler(y,8,13):
            counts=np.bincount(y[batch],minlength=3)
            self.assertEqual(len(batch),8);self.assertLessEqual(counts.max()-counts.min(),1)
    def test_tiny_end_to_end_training(self):
        # One epoch, explicit temporary synthetic fixtures; no published output.
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch,numpy as np
        import pandas as pd
        from src.utils.config import load_config
        from src.data.schema import Trial
        from src.preprocessing.pipeline import prepare
        from src.train.runner import run
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=load_config("configs/deap.yaml")
            cfg["processed_dir"]=str(root/"prepared");cfg["expected_subjects"]=5
            cfg["subject_groups"]=[[1],[2],[3],[4],[5]]
            cfg["encoder"].update(hidden=16,layers=1,student_head_hidden=8,rank=4)
            cfg["training"].update(teacher_epochs=1,student_epochs=1,batch_size=4)
            rng=np.random.default_rng(42);trials=[]
            for subject in range(1,6):
                for label in range(4):
                    f=root/f"{subject}_{label}.npz"
                    np.savez(f,features=rng.normal(size=(1,10,650)).astype("float32"),frame_mask=np.ones((1,10),bool))
                    eeg=rng.normal(size=(768,32)).astype("float32")
                    trials.append(Trial(subject,str(label+1),str(label+1),label,eeg,128,feature_file=f))
            with patch("src.preprocessing.pipeline.deap_trials",return_value=iter(trials)):
                prepare(cfg)
            run(cfg,root/"out","cpu",fold_ids=[1],seeds=[13])
            for name in ["Student","Teacher","EEG-only Baseline"]:
                pred=root/"out"/"predictions"/"DEAP"/"primary"/name/"fold_01"/"seed_13.csv"
                rows=pd.read_csv(pred)
                self.assertEqual(len(rows),4)
                self.assertTrue((rows.Subject_ID==1).all())
                np.testing.assert_allclose(rows[[f"prob_{i}" for i in range(4)]].sum(1),1,atol=1e-5)
