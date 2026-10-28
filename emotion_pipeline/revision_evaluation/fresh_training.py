"""Optional fresh-model protocol for datasets without an untouched test split.

Never loads an existing emotion-trained checkpoint. Reuses the repository's
variant-specific training functions, with new output paths and a held-out test
manifest that is NEVER passed to a trainer. This is a NEW experiment, not a
retroactive validation of the original checkpoint or an external-dataset test.
"""

import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from ..config import get_paths_for, TrainConfig
from ..attention_config import AttentionModelConfig
from ..extended_config import ExtendedTrainConfig
from ..dataset_registry import get_dataset_info
from ..models.dinov2_multitask_extended import create_model
from ..run_revision_prototypes import sha256
from .core import fingerprint, write_json
from .runtime import ManifestImages


def grouped_three_way_split(labels, groups, seed):
    labels=np.asarray(labels); groups=np.asarray(groups)
    for group in np.unique(groups):
        if len(np.unique(labels[groups==group]))!=1:
            raise ValueError("Identical image bytes carry conflicting emotion labels")
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    folds=[held for _,held in splitter.split(np.zeros(len(labels)),labels,groups)]
    result=dict(train=np.concatenate(folds[2:]),validation=folds[1],test=folds[0])
    expected=set(labels)
    for name,ids in result.items():
        if set(labels[ids])!=expected: raise ValueError(f"Class missing in new {name} split; need more independent examples/groups")
    for a,b in (("train","validation"),("train","test"),("validation","test")):
        if set(groups[result[a]])&set(groups[result[b]]): raise AssertionError("Content-group leakage")
    return {name:sorted(ids.tolist()) for name,ids in result.items()}


def scale_va_from_train(frame, training_indices):
    frame=frame.copy(); parameters={}
    for name in ("valence","arousal","dominance"):
        if name not in frame:
            if name in {"valence","arousal"}: raise ValueError("Fresh multitask training requires raw valence/arousal columns for training-only scaling")
            continue
        values=pd.to_numeric(frame[name],errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all(): raise ValueError(f"Non-finite {name} targets")
        low,high=float(values[training_indices].min()),float(values[training_indices].max())
        scale=high-low if high>low else 1.
        frame[f"{name}_scaled"]=(values-low)/scale  # no test-fitted extrema or clipping
        parameters[name]=dict(train_min=low,train_max=high,scale=scale)
    return frame,parameters


def prepare_splits(name,settings,args,directory):
    if name not in {"emotion6","dvisa"}: raise ValueError("Fresh resplitting is supported only for Emotion6 and D-ViSA")
    info=get_dataset_info(name); paths=get_paths_for(name)
    root=Path(settings.get("img_root",paths.img_root))
    original_train=Path(settings.get("train_csv",paths.train_csv))
    original_validation=Path(settings.get("validation_csv",paths.test_csv))
    frames=[]; image_paths=[]
    for csv_path in (original_train,original_validation):
        dataset=ManifestImages(info,csv_path,root)
        frames.append(dataset.df); image_paths.extend(dataset.paths)
    frame=pd.concat(frames,ignore_index=True)
    if name=="dvisa" and "dominance" not in frame:
        raise ValueError("Fresh D-ViSA training uses three affect targets and requires raw dominance as well as valence/arousal")
    if len(image_paths)!=len(set(image_paths)): raise ValueError("Original manifests overlap; resolve duplicate paths before constructing a new split")
    directory.mkdir(parents=True,exist_ok=True)
    hash_cache=directory/"source_hashes.json"
    cache=json.loads(hash_cache.read_text()) if hash_cache.exists() else {}
    hashes=[]
    for number,path in enumerate(image_paths):
        file=Path(path); stat=file.stat(); stamp=[stat.st_size,stat.st_mtime_ns]
        if path not in cache or cache[path]["stat"]!=stamp:
            cache[path]=dict(stat=stamp,sha256=sha256(file))
        hashes.append(cache[path]["sha256"])
        if number%100==0: write_json(hash_cache,cache)
    write_json(hash_cache,cache)
    mapping={label:i for i,label in enumerate(info.class_names)}
    labels=frame["label_str"].map(mapping).to_numpy(dtype=int)
    split=grouped_three_way_split(labels,hashes,args.split_seed)
    scaled,scaling=scale_va_from_train(frame,split["train"])
    protocol=dict(dataset=name,class_names=info.class_names,split_seed=args.split_seed,
                  source_manifests=[dict(path=str(p.resolve()),sha256=sha256(p)) for p in (original_train,original_validation)],
                  source_content_sha256=hashes,source_paths=image_paths,split_indices=split,va_scaling=scaling,
                  warning="New 60/20/20 content-grouped split for FRESH models only. Original emotion checkpoints have seen parts of this corpus and cannot be evaluated as held out on this split.",
                  grouping="Exact image-byte hashes; recompressed/near-duplicate images are not detected.")
    signature=fingerprint(protocol)
    manifest=directory/"split_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["signature"]!=signature:
        raise ValueError("Fresh-training split protocol changed; choose another output directory")
    write_json(manifest,dict(signature=signature,protocol=protocol))
    outputs={}
    for part,ids in split.items():
        output=directory/f"{part}.csv"
        temporary=output.with_suffix(".csv.tmp")
        scaled.iloc[ids].to_csv(temporary,index=False); temporary.replace(output)
        outputs[part]=output
    return info,root,outputs,signature


def variant_config(name,variant,args,n_classes):
    config_type={"base":TrainConfig,"attention":AttentionModelConfig,"extended":ExtendedTrainConfig}[variant]
    return replace(config_type(),num_emotions=n_classes,va_dims=3 if name=="dvisa" else 2,
                   device=args.device,backbone_name=args.backbone,image_size=args.image_size,
                   batch_size=args.training_batch_size,num_workers=args.training_workers,seed=args.seed,
                   epochs_probe=args.probe_epochs,epochs_finetune=args.finetune_epochs,
                   lr_head=1e-4 if name=="dvisa" else 5e-5,lr_backbone=5e-6 if name=="dvisa" else 1e-6,
                   weight_decay=.1 if name=="dvisa" else .3,dropout=.4 if name=="dvisa" else .6,
                   lam_va=.8 if name=="dvisa" else 2.)


def prepare_and_train(name,settings,args,directory,prepare_only=False):
    from .. import run_train_shared as shared
    from ..training.class_weight_provider import CsvClassWeightProvider
    info,root,splits,split_signature=prepare_splits(name,settings,args,directory/"splits")
    if prepare_only:
        return dict(prepared_only=True,dataset=name,split_directory=str((directory/"splits").resolve()),
                    caution="Not valid held-out evidence for any original checkpoint; fresh training still required")
    variants=list(dict.fromkeys(args.variants+args.evaluators+[args.critic_variant]))
    package=Path(__file__).resolve().parents[1]
    code_files=[package/"run_train_shared.py",Path(__file__).resolve()]+list((package/"training").glob("*.py"))+list((package/"models").glob("*.py"))
    training_code=fingerprint({str(path.relative_to(package)):sha256(path) for path in code_files})
    checkpoints={}
    for variant in variants:
        cfg=variant_config(name,variant,args,len(info.class_names))
        output=directory/"checkpoints"/variant; output.mkdir(parents=True,exist_ok=True)
        signature=fingerprint(dict(split_signature=split_signature,variant=variant,config=asdict(cfg),
                                   training_code_sha256=training_code,torch_version=str(torch.__version__),
                                   initialization="generic DINOv2 pretrained backbone and freshly initialized task heads"))
        marker=output/"TRAINING_COMPLETE.json"
        checkpoint=output/"best_model.pt"
        if marker.exists():
            completed=json.loads(marker.read_text())
            if completed["signature"]!=signature or sha256(checkpoint)!=completed["checkpoint_sha256"]:
                raise ValueError("Fresh checkpoint protocol/hash changed; use another output directory")
        else:
            print(f"FRESH TRAINING {name}/{variant}; held-out TEST is never passed to this trainer",flush=True)
            torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
            train_ds=info.dataset_cls(str(splits["train"]),str(root),transform=shared.make_transforms(cfg.image_size,True))
            validation_ds=info.dataset_cls(str(splits["validation"]),str(root),transform=shared.make_transforms(cfg.image_size,False))
            train_loader=DataLoader(train_ds,batch_size=cfg.batch_size,shuffle=True,num_workers=cfg.num_workers,
                                    pin_memory=args.device.startswith("cuda"),generator=torch.Generator().manual_seed(args.seed))
            val_loader=DataLoader(validation_ds,batch_size=cfg.batch_size,shuffle=False,num_workers=cfg.num_workers,pin_memory=args.device.startswith("cuda"))
            weights=CsvClassWeightProvider(splits["train"],label_field="label_str",class_names_override=info.class_names).get()
            model=create_model(model_type="baseline" if variant=="base" else cfg.model_type,
                               backbone_name=cfg.backbone_name,dropout=cfg.dropout,use_cls_plus_patchmean=True,
                               num_queries=getattr(cfg,"num_queries",1),num_heads=getattr(cfg,"num_attention_heads",4),
                               num_emotions=cfg.num_emotions,va_dims=cfg.va_dims)
            old_checkpoint_function=shared.get_checkpoint_dir
            shared.get_checkpoint_dir=lambda run_name: directory/"checkpoints"/run_name
            started=time.perf_counter()
            try:
                if variant=="base": shared.train_base(model,cfg,train_loader,val_loader,"multitask")
                elif variant=="extended": shared.train_extended_multitask(model,cfg,train_loader,val_loader,weights)
                else: shared.train_attention_multitask(model,cfg,train_loader,val_loader,weights)
            finally:
                shared.get_checkpoint_dir=old_checkpoint_function
            if not checkpoint.is_file(): raise RuntimeError("Training did not save a best checkpoint")
            write_json(marker,dict(signature=signature,split_signature=split_signature,checkpoint_sha256=sha256(checkpoint),
                       elapsed_seconds=time.perf_counter()-started,config=asdict(cfg),
                       initialization="No emotion-trained checkpoint loaded; generic pretrained backbone, new task heads",
                       selection="Validation split only; held-out test CSV never passed to a trainer",
                       limitation="Freshly retrained variant, not the original checkpoint; frozen pretrained DINO may have unknown pretraining image exposure"))
            del model
            if args.device.startswith("cuda"): torch.cuda.empty_cache()
        checkpoints[variant]=dict(path=str(checkpoint.resolve()),heads=getattr(cfg,"num_attention_heads",4))
    override=dict(img_root=str(root.resolve()),train_csv=str(splits["train"].resolve()),
                  validation_csv=str(splits["validation"].resolve()),eval_csv=str(splits["test"].resolve()),
                  eval_role="held_out_test",checkpoints=checkpoints,
                  fresh_training_provenance=str((directory/"splits"/"split_manifest.json").resolve()))
    write_json(directory/"evaluation_paths.json",{name:override})
    return override
