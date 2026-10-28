"""Synthetic software tests; never evidence of scientific effectiveness."""
import contextlib
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.color import rgb2lab

from emotion_pipeline.run_revision_comprehensive import build_parser,resolve_args,execute,setup_dataset
from emotion_pipeline.revision_evaluation.comprehensive_utils import sample_up_to,crossed_summary,paired_factorial_rows,ChromaPrior,content_overlap_audit
from emotion_pipeline.revision_evaluation.comprehensive_stages import FACTORS,comprehensive_methods,luminance_matched_chroma,make_control_masks,paired_control_rows
from emotion_pipeline.revision_evaluation.fresh_training import grouped_three_way_split,scale_va_from_train,prepare_and_train
from emotion_pipeline.tests import test_revision_evaluation as previous_tests


class ExpandedMathTests(unittest.TestCase):
    def test_caps_all_nested_and_seeded(self):
        labels=np.repeat([0,1],[20,4])
        small=sample_up_to(labels,2,42); large=sample_up_to(labels,6,42)
        self.assertTrue(set(small)<=set(large))
        self.assertEqual(len(large),10)
        self.assertEqual(sample_up_to(labels,0,42),list(range(24)))
        self.assertNotEqual(large,sample_up_to(labels,6,123))

    def test_crossed_bootstrap_does_not_count_targets_as_images(self):
        rows=[dict(seed=s,image_index=i,value=s+i,method="x") for s in [0,2] for i in [0,1,2]]
        original=crossed_summary(rows,["method"],["value"],100,42)[0]["metrics"]["value"]
        repeated=crossed_summary(rows+rows,["method"],["value"],100,42)[0]["metrics"]["value"]
        self.assertEqual(original["mean"],2.)
        self.assertEqual(original["ci95"],repeated["ci95"])
        self.assertEqual(original["n_complete_images"],3)
        self.assertGreater(original["seed_sd"],0)

    def test_crossed_missing_seed_image_reports_coverage(self):
        rows=[dict(seed=0,image_index=0,value=1),dict(seed=1,image_index=0,value=3),dict(seed=0,image_index=1,value=8)]
        result=crossed_summary(rows,[],["value"],10,2)[0]["metrics"]["value"]
        self.assertEqual(result["n_complete_images"],1)
        self.assertEqual(result["n_available_images"],2)
        self.assertEqual(result["mean"],2)

    def test_sixteen_cells_and_known_factorial_effects(self):
        rows=[]
        for method in comprehensive_methods():
            rows.append(dict(method,seed=42,image_index=0,target="a",evaluator="base",
                gain=2*(method["extraction"]=="regional")+3*(method["weighting"]=="importance")+
                4*(method["mass"]=="learned")+5*(method["assignment"]=="soft")))
        self.assertEqual(len(rows),16)
        effects={r["effect"]:r["value"] for r in paired_factorial_rows(rows,"gain",FACTORS)}
        self.assertEqual(effects["extraction"],2)
        self.assertEqual(effects["mass"],4)
        self.assertEqual(effects["extraction x mass"],0)
        self.assertEqual(paired_factorial_rows(rows[:-1],"gain",FACTORS),[])

    def test_score_independent_mask_does_not_change_with_critic_ranking(self):
        segments=np.repeat(np.arange(4)[:,None],8,axis=1)
        first,meta=make_control_masks(segments,np.arange(4),42)
        second,_=make_control_masks(segments,-np.arange(4),42)
        np.testing.assert_array_equal(first["score_independent_region"],second["score_independent_region"])
        self.assertFalse(np.array_equal(first["attributed"],second["attributed"]))
        self.assertEqual(first["attributed"].sum(),first["shifted_area_control"].sum())

    def test_luminance_matched_chroma_preserves_l_and_unmasked_pixels(self):
        rng=np.random.default_rng(3)
        lab=rgb2lab(rng.random((12,12,3)))
        mask=np.zeros((12,12),bool); mask[3:8,4:9]=True
        changed=luminance_matched_chroma(lab,mask)
        np.testing.assert_array_equal(changed[...,0],lab[...,0])
        np.testing.assert_array_equal(changed[~mask],lab[~mask])
        self.assertTrue(np.isfinite(changed).all())

    def test_counterfactual_contrasts_are_paired_on_image_and_evaluator(self):
        rows=[dict(image_index=0,evaluator="base",mask=mask,control=control,
                   logit_drop=value,probability_drop=value/10,operational_failure=0)
              for mask,control,value in [("attributed","neutral",4),("shifted_area_control","neutral",1),
                                         ("attributed","inpaint_chroma",-2)]]
        spatial,neutral=paired_control_rows(rows)
        self.assertEqual(spatial[0]["attributed_minus_shifted_logit_drop"],3)
        self.assertEqual(neutral[0]["logit_drop_minus_neutral"],-6)
        self.assertEqual(neutral[0]["sign_agreement_with_neutral"],0)

    def test_chroma_prior_is_a_finite_support_proxy(self):
        histogram=np.zeros((32,32)); histogram[16,16]=100
        prior=ChromaPrior(histogram)
        neutral=np.full((8,8,3),128,dtype=np.uint8)
        red=np.full((8,8,3),[255,0,0],dtype=np.uint8)
        self.assertLess(prior.nll(neutral),prior.nll(red))

    def test_train_only_va_scaling_does_not_fit_test_extrema(self):
        frame=pd.DataFrame(dict(valence=[0,1,100],arousal=[2,4,200]))
        scaled,parameters=scale_va_from_train(frame,[0,1])
        self.assertEqual(parameters["valence"]["train_max"],1)
        self.assertEqual(scaled.valence_scaled.tolist(),[0,1,100])

    def test_grouped_fresh_splits_never_cross_identical_content(self):
        labels=np.repeat(np.arange(3),20)
        groups=np.array([f"{c}-{i//2}" for c in range(3) for i in range(20)])
        split=grouped_three_way_split(labels,groups,42)
        self.assertEqual(sorted(i for values in split.values() for i in values),list(range(60)))
        for a,b in (("train","validation"),("train","test"),("validation","test")):
            self.assertFalse(set(groups[split[a]])&set(groups[split[b]]))
        with self.assertRaises(ValueError):
            grouped_three_way_split([0,1],["same","same"],42)


class ComprehensiveIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture=previous_tests.RunnerIntegrationTests(); self.fixture.setUp()
        self.root=self.fixture.root
        # The old toy fixture intentionally reused image bytes across splits.
        # Add distinct corner markers so the strict content audit is meaningful.
        for i,path in enumerate(sorted(self.root.rglob("*.png"))):
            with Image.open(path) as image:
                image=image.copy(); image.putpixel((0,0),(i,255-i,99)); image.save(path)
        self.args=resolve_args(build_parser().parse_args([
            "--output-dir",str(self.root/"expanded"),"--paths-json",str(self.fixture.paths_json),
            "--checkpoint-root",str(self.root/"checkpoints"),"--datasets","emoset_new","--critic-datasets","emoset_new",
            "--variants","attention","--evaluators","attention","--quality","basic","--device","cpu",
            "--image-size","28","--train-per-class","200","--eval-per-class","50","--critic-per-class","2",
            "--seeds","42","123","--bootstrap","10","--threads","1","--global-k","2","--palette-k","2",
            "--kmeans-samples","32","--pixels-per-image","32","--pixels-per-class","32","--segments","4","--regions","2"]))

    def tearDown(self): self.fixture.tearDown()

    def pipeline(self):
        cfg=SimpleNamespace(image_size=28,device="cpu")
        with patch("emotion_pipeline.revision_evaluation.runtime.load_critic",return_value=(previous_tests.ToyCritic().eval(),cfg)) as loader:
            with contextlib.redirect_stdout(io.StringIO()): execute(self.args)
        return loader.call_count

    def test_all_stages_two_seeds_fixed_evaluation_and_resume(self):
        self.pipeline()
        root=self.args.output_dir/"emoset_new"
        first=json.loads((root/"seeds/42/selection.json").read_text())
        second=json.loads((root/"seeds/123/selection.json").read_text())
        self.assertEqual(first["fixed_evaluation_indices"],second["fixed_evaluation_indices"])
        rows=[row for p in (root/"seeds/42/factorial_quality/images").glob("*.json") for row in json.loads(p.read_text())]
        self.assertEqual(len(rows),16*7*17)
        summary=json.loads((root/"aggregate/summary.json").read_text())
        self.assertEqual(summary["seeds"],[42,123])
        self.assertEqual(summary["n_unique_images"],16)
        controls=[row for p in (root/"counterfactuals/images").glob("*.json") for row in json.loads(p.read_text())]
        self.assertEqual(len(controls),16*3*11)
        self.assertEqual(self.pipeline(),0)
        self.args.tau=13
        with self.assertRaisesRegex(ValueError,"Protocol changed"): self.pipeline()

    def test_preflight_accepts_explicit_up_to_caps_and_records_counts(self):
        self.args.preflight_only=True; self.pipeline()
        manifest=json.loads((self.args.output_dir/"manifest.json").read_text())["protocol"]
        meta=manifest["datasets"]["emoset_new"]
        self.assertEqual(meta["training_counts_by_seed"]["42"],[1]*8)
        self.assertEqual(meta["evaluation_class_counts"],[2]*8)

    def test_full_quality_startup_reaches_preflight_when_lpips_is_available(self):
        self.args.quality="full"
        self.args.preflight_only=True
        with patch("emotion_pipeline.run_revision_comprehensive.importlib.util.find_spec",return_value=object()) as lookup:
            self.assertEqual(self.pipeline(),0)
        lookup.assert_called_once_with("lpips")
        protocol=json.loads((self.args.output_dir/"manifest.json").read_text())["protocol"]
        self.assertEqual(protocol["settings"]["quality"],"full")
        self.assertIn("torch",protocol["versions"])

    def test_full_quality_missing_lpips_has_actionable_error_before_writes(self):
        self.args.quality="full"
        with patch("emotion_pipeline.run_revision_comprehensive.importlib.util.find_spec",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"Install lpips==0.1.4"):
                self.pipeline()
        self.assertFalse(self.args.output_dir.exists())

    def test_full_quality_fresh_heldout_reaches_training_startup(self):
        self.args.quality="full"
        self.args.fresh_heldout=True
        self.args.require_heldout=True
        self.args.datasets=["emoset_new","emotion6","dvisa"]
        self.args.critic_datasets=self.args.datasets
        with patch("emotion_pipeline.run_revision_comprehensive.importlib.util.find_spec",return_value=object()):
            with patch("emotion_pipeline.revision_evaluation.fresh_training.prepare_and_train",side_effect=RuntimeError("Reached fresh-training boundary")) as trainer:
                with self.assertRaisesRegex(RuntimeError,"Reached fresh-training boundary"):
                    self.pipeline()
        self.assertEqual(trainer.call_args.args[0],"emotion6")

    def test_exact_content_overlap_is_rejected(self):
        data=setup_dataset("emoset_new",self.fixture.overrides,self.args)
        from shutil import copyfile
        copyfile(data["train"].paths[0],data["evaluation"].paths[0])
        with self.assertRaisesRegex(ValueError,"content overlaps"):
            content_overlap_audit(data,[0],[0],self.root/"audit")

    def test_validation_cannot_satisfy_require_heldout(self):
        overrides=json.loads(self.fixture.paths_json.read_text())
        overrides["emoset_new"].update(eval_csv=str(self.root/"emoset_val_20.csv"),eval_role="validation_used_for_selection")
        self.args.require_heldout=True; self.args.critic_per_class=1
        with self.assertRaisesRegex(ValueError,"validation data"):
            setup_dataset("emoset_new",overrides,self.args)


class FreshTrainingIntegrationTests(unittest.TestCase):
    def test_all_three_original_trainers_use_only_new_train_and_validation(self):
        from emotion_pipeline.dataset_registry import get_dataset_info
        from emotion_pipeline import run_train_shared as shared
        class TinyModel(torch.nn.Module):
            def __init__(self,**kwargs):
                super().__init__()
                self.backbone=torch.nn.Linear(3,8)
                self.attention_pooling=torch.nn.Linear(8,8)
                self.emotion_head=torch.nn.Linear(8,kwargs["num_emotions"])
                self.va_head=torch.nn.Linear(8,kwargs["va_dims"])
            def forward(self,x):
                x=self.attention_pooling(self.backbone(x.mean(dim=(2,3))))
                return self.emotion_head(x),self.va_head(x)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); names=get_dataset_info("emotion6").class_names
            rows=[]
            for c,name in enumerate(names):
                (root/name).mkdir()
                for i in range(20):
                    filename=f"{name}/{i}.png"
                    Image.new("RGB",(32,32),(c*30,i*10,77)).save(root/filename)
                    rows.append(dict(filename=filename,valence=i/20,arousal=c/6))
            frame=pd.DataFrame(rows)
            frame.iloc[::2].to_csv(root/"original_train.csv",index=False)
            frame.iloc[1::2].to_csv(root/"original_val.csv",index=False)
            settings=dict(img_root=str(root),train_csv=str(root/"original_train.csv"),validation_csv=str(root/"original_val.csv"))
            args=resolve_args(build_parser().parse_args(["--output-dir",str(root/"output"),"--device","cpu",
                "--image-size","28","--probe-epochs","1","--finetune-epochs","1","--training-workers","0","--threads","1","--training-batch-size","32"]))
            original_functions={name:getattr(shared,name) for name in ("train_base","train_extended_multitask","train_attention_multitask")}
            observed=[]
            def record(name):
                def wrapped(model,cfg,train_loader,val_loader,*rest):
                    observed.append((set(train_loader.dataset.df.filename),set(val_loader.dataset.df.filename)))
                    return original_functions[name](model,cfg,train_loader,val_loader,*rest)
                return wrapped
            original_checkpoint_function=shared.get_checkpoint_dir
            with contextlib.ExitStack() as stack:
                constructor=stack.enter_context(patch("emotion_pipeline.revision_evaluation.fresh_training.create_model",side_effect=TinyModel))
                for name in original_functions: stack.enter_context(patch.object(shared,name,side_effect=record(name)))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                result=prepare_and_train("emotion6",settings,args,root/"fresh")
                self.assertEqual(constructor.call_count,3)
                # A completed resume must not initialise or train any model again.
                again=prepare_and_train("emotion6",settings,args,root/"fresh")
                self.assertEqual(constructor.call_count,3)
            self.assertEqual(result,again)
            test_names=set(pd.read_csv(result["eval_csv"]).filename)
            self.assertEqual(len(observed),3)
            for training,validation in observed:
                self.assertFalse(training & validation)
                self.assertFalse(test_names & (training|validation))
            self.assertIs(shared.get_checkpoint_dir,original_checkpoint_function)
            for variant in ("base","attention","extended"):
                self.assertTrue(Path(result["checkpoints"][variant]["path"]).is_file())
                self.assertTrue((root/"fresh/checkpoints"/variant/"TRAINING_COMPLETE.json").is_file())


if __name__=="__main__": unittest.main()
