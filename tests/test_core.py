import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from src.utils.config import load_config
from src.data.splits import folds,teacher_split,loso,stimulus_split,partition_indices
from src.data.deap_loader import label_quadrant
from src.data.schema import Trial,CHANNELS,channel_order
from src.preprocessing.eeg import window_plan,extract_at,resample,MinMax
from src.preprocessing.pipeline import prepare,fit_fold
from src.eval.permutation import permute_trial_labels,sign_flip
from src.eval.metrics import score,check_probabilities,matched_predictions
from src.eval.confusion import aggregate_cm
from src.eval.roc import macro_roc
from src.eval.probe import run_probe,split_probe
from src.eval.statistics import comparison

class Core(unittest.TestCase):
    def test_splits(self):
        for name,n in [("deap",32),("mahnob",27)]:
            c=load_config(f"configs/{name}.yaml")
            splits=folds(c)
            self.assertEqual(len(set(sum([list(x.test) for x in splits],[]))),n)
            self.assertEqual(len(list(loso(c))),n)
            for s in splits:stimulus_split(s,range(20))
            if name=="deap":
                t=[teacher_split(c,s,c["video_subjects"]) for s in splits]
                self.assertEqual([len(s.train) for s in t],[13,10,10,12,18])
                self.assertEqual(t[0].val,(20,21,22))
                self.assertEqual(len(t[-1].test),0)
    def test_preprocessing(self):
        d=load_config("configs/deap.yaml");m=load_config("configs/mahnob.yaml")
        self.assertEqual(len(window_plan(60*128,128,d)),55)
        self.assertEqual(len(window_plan(36*256,256,m)),11)
        self.assertEqual(window_plan(15*256,256,m),[])
        x=np.ones((36*256,32));self.assertEqual(extract_at(resample(x,256),window_plan(len(x),256,m)).shape,(11,256,32))
        a=np.array([[0,2],[1,4]],float);s=MinMax();s.update(a);np.testing.assert_allclose(s(np.array([[4,0],[.5,3]])),[[1,0],[.5,.5]])
        self.assertEqual(label_quadrant(5,5),0);self.assertEqual(label_quadrant(4,5),2)
        self.assertEqual(channel_order(CHANNELS[::-1]),list(range(31,-1,-1)))
    def test_prepare_train_only_scaler(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=load_config("configs/deap.yaml");c["processed_dir"]=tmp;c["expected_subjects"]=5;c["subject_groups"]=[[1],[2],[3],[4],[5]];c["training"]["teacher_epochs"]=1
            r=np.random.default_rng(42)
            # Tiny synthetic unit-test fixture: not part of empirical data or outputs.
            trials=[Trial(i,"1","1",i%4,r.uniform(0,1,(60*128,32)).astype("float32")+100*(i==1),128) for i in range(1,6)]
            with patch("src.preprocessing.pipeline.deap_trials",return_value=iter(trials)):
                prepare(c,eeg_only=True)
            root=fit_fold(c,folds(c)[0]);z=np.load(root/"scale.npz")
            self.assertLess(float(z["ehi"].max()),2)
            self.assertTrue((root/"DONE.json").exists())
            self.assertEqual(root,fit_fold(c,folds(c)[0]))
    def test_label_permutation(self):
        df=pd.DataFrame({"Subject_ID":[1]*8+[2]*8,"Trial_ID":list(np.repeat(range(4),2))*2,"y_true":list(np.repeat(range(4),2))*2})
        tr=np.arange(8);y=permute_trial_labels(df,tr,2)
        np.testing.assert_array_equal(y[8:],df.y_true.to_numpy()[8:])
        self.assertEqual(sorted(y[:8]),sorted(df.y_true[:8]))
        self.assertTrue(all(y[i]==y[i+1] for i in range(0,8,2)))
    def test_metrics_and_figures(self):
        y=np.tile(np.arange(4),7);p=np.eye(4)[y]*.8+.05
        g=pd.DataFrame({"y_true":y,"y_pred":p.argmax(1),"Fold":1,"Seed":13,**{f"prob_{i}":p[:,i] for i in range(4)}})
        self.assertEqual(score(y,y,4)["accuracy"],100)
        check_probabilities(g,4)
        g2=g.copy();g2.Seed=42;g2=pd.concat([g,g2])
        mean,sd,raw=aggregate_cm(g2,4);np.testing.assert_allclose(mean.sum(1),100)
        f,t,a=macro_roc(g,4);self.assertAlmostEqual(a,1);self.assertTrue(np.all((t>=0)&(t<=1)))
    def test_probe_trial_disjoint(self):
        meta=pd.DataFrame([(s,str(t),w,t%2) for s in range(1,4) for t in range(5) for w in range(2)],columns=["Subject_ID","Trial_ID","Window_ID","y_true"])
        tr,te=split_probe(meta);self.assertFalse(set(map(tuple,meta.loc[tr,["Subject_ID","Trial_ID"]].to_numpy()))&set(map(tuple,meta.loc[te,["Subject_ID","Trial_ID"]].to_numpy())))
        z=np.eye(3)[meta.Subject_ID.to_numpy()-1];result,p=run_probe(z,meta)
        self.assertEqual(result["K"],3);self.assertEqual(result["test_trials"],3)
    def test_paired_statistics(self):
        a=pd.DataFrame([(1,seed,s,str(t),0,t%2,t%2) for seed in (13,42) for s in (1,2) for t in range(3)],columns=["Fold","Seed","Subject_ID","Trial_ID","Window_ID","y_true","y_pred"])
        b=a.copy();b.y_pred=1-b.y_true
        self.assertAlmostEqual(comparison(a,b,20,20)["accuracy_gap"],100)
        self.assertGreater(sign_flip([1,1,1],20),0)

if __name__=="__main__":unittest.main()
