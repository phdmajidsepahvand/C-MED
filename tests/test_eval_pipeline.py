"""Integration test for the reporting stack. Outputs remain in a temp directory."""
import unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from scripts.consistency_check import check
from scripts.generate_tables import tables
from scripts.generate_figures import figures
from scripts.recompute_primary import recompute
from scripts.export_subject_splits import export_splits
from scripts.audit_deposit import audit
import contextlib,io
class OutputPipeline(unittest.TestCase):
    def test_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);rng=np.random.default_rng(42)
            # Tiny artificial fixture exclusively to test file formats and math.
            records=[]
            for seed in [13,42]:
                for subject in range(1,7):
                    for trial in range(4):
                        for window in range(2):
                            for model in ["Student","EEG-only Baseline","Teacher"]:
                                if model=="Teacher" and subject>3:continue
                                prob=rng.dirichlet(np.ones(4))
                                records.append(dict(Dataset="DEAP",Protocol="primary",Model=model,Fold=1,Seed=seed,
                                    Subject_ID=subject,Trial_ID=str(trial),Window_ID=window,Stimulus_ID=str(trial),
                                    gender="male" if subject%2 else "female",has_face=int(subject<=3),y_true=trial,
                                    y_pred=int(prob.argmax()),n_classes=4,**{f"prob_{i}":prob[i] for i in range(4)}))
            df=pd.DataFrame(records);p=out/"predictions"/"test_fixture.csv";p.parent.mkdir();df.to_csv(p,index=False)
            check(out);tables(out,allow_incomplete=True);figures(out);recompute(out,allow_incomplete=True)
            self.assertTrue((out/"recomputed_primary"/"DEAP_per_class.csv").is_file())
            self.assertTrue((out/"recomputed_primary"/"DEAP_matched.csv").is_file())
            self.assertTrue((out/"tables"/"main_performance.csv").is_file())
            self.assertTrue((out/"tables"/"matched_teacher_student_baseline.csv").is_file())
            self.assertTrue((out/"figures"/"roc_DEAP.pdf").is_file())
            self.assertTrue((out/"figures"/"confusion_matrices.json").is_file())

    def test_release_split_export_and_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            export_splits(out/"splits")
            for name,n in [("deap",32),("mahnob",27)]:
                d=pd.read_csv(out/"splits"/f"{name}_outer.csv")
                self.assertEqual(len(d),5*n)
                self.assertTrue((d.groupby(["Fold","Subject_ID"]).size()==1).all())
                self.assertTrue((d[d.Partition=="test"].groupby("Subject_ID").size()==1).all())
            t=pd.read_csv(out/"splits"/"deap_teacher.csv")
            self.assertEqual(len(t[(t.Fold==1)&(t.Partition=="train")]),13)
            self.assertEqual(set(t[(t.Fold==1)&(t.Partition=="val")].Subject_ID),{20,21,22})
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(audit(out/"empty_outputs"))
