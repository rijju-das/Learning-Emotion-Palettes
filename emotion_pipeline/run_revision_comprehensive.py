"""Expanded, paired, multi-dataset revision protocol. Never edits a manuscript.

Separate entry point and output folders from run_revision_evaluation (v1).
Full defaults: all three datasets, three palette seeds, up to 200 train and
50 evaluation images/class. A per-class cap of 0 selects the entire split.
These defaults are a declared protocol, not a promise of deadline completion.
"""

import copy
import fcntl
import importlib.metadata
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .run_revision_evaluation import build_parser as legacy_parser, resolve_args as legacy_resolve, code_hash
from .revision_evaluation.core import fingerprint, write_json, write_npz


def nonnegative(value):
    value=int(value)
    if value < 0:
        raise ValueError("Must be >=0; 0 means all available images")
    return value


def build_parser():
    parser=legacy_parser()
    parser.description=__doc__
    parser.set_defaults(datasets=["emoset_new","emotion6","dvisa"], critic_datasets=["emoset_new","emotion6","dvisa"])
    for action in parser._actions:
        if action.dest=="datasets": action.help="Palette/transfer/control datasets; default: emoset_new emotion6 dvisa"
        if action.dest=="critic_datasets": action.help="Recognition-report datasets; default: emoset_new emotion6 dvisa"
        if action.dest in {"train_per_class","eval_per_class"}:
            action.type=nonnegative
            action.help="Upper bound per class, or 0 for ALL images; insufficient classes use all available rows and record counts"
    parser.add_argument("--seeds",nargs="+",type=int,help="Palette construction/sampling seeds; full default: 42 123 2026; pilot: 42")
    parser.add_argument("--eval-seed",type=int,default=42,help="Fixed evaluation-image/mask seed shared by ALL palette seeds")
    parser.add_argument("--evaluators",nargs="+",choices=["base","attention","extended"],default=["base","attention","extended"])
    parser.add_argument("--reuse-critic-from",type=Path,help="Optional completed v1/v2 run with identical checkpoints/manifests/preprocessing and full required predictions")
    parser.add_argument("--require-heldout",action="store_true",help="Reject checkpoint-selection validation splits; needs untouched data or --fresh-heldout")
    parser.add_argument("--fresh-heldout",action="store_true",help="Freshly retrain Emotion6/D-ViSA variants from generic pretrained DINO on new content-grouped splits, then evaluate. Potentially substantial runtime.")
    parser.add_argument("--probe-epochs",type=int,default=100,help="Fresh-training maximum probe epochs; original early stopping retained")
    parser.add_argument("--finetune-epochs",type=int,default=20,help="Fresh-training maximum finetuning epochs where the original variant uses finetuning")
    parser.add_argument("--training-workers",type=int,default=2)
    parser.add_argument("--training-batch-size",type=int,default=64)
    parser.add_argument("--split-seed",type=int,default=20260920)
    return parser


def resolve_args(args):
    requested_train=args.train_per_class
    requested_eval=args.eval_per_class
    args=legacy_resolve(args)
    full=args.mode=="full"
    args.train_per_class=requested_train if requested_train is not None else (200 if full else 2)
    args.eval_per_class=requested_eval if requested_eval is not None else (50 if full else 1)
    args.seeds=list(dict.fromkeys(args.seeds or ([42,123,2026] if full else [42])))
    args.evaluators=list(dict.fromkeys([args.critic_variant]+args.evaluators))
    if any(seed<0 for seed in args.seeds) or args.eval_seed<0 or args.split_seed<0:
        raise ValueError("Seeds must be nonnegative")
    if args.probe_epochs<1 or args.finetune_epochs<1 or args.training_batch_size<1 or args.training_workers<0:
        raise ValueError("Invalid training limits")
    return args


def setup_dataset(name,overrides,args):
    from .revision_evaluation.runtime import resolve_dataset
    from .revision_evaluation.comprehensive_utils import sample_up_to
    probe=copy.copy(args)
    probe.train_per_class=1; probe.eval_per_class=1
    probe.variants=list(dict.fromkeys(args.variants+args.evaluators))
    # resolve_dataset otherwise loads only the primary critic for datasets that
    # are requested for transfers but excluded from recognition reporting.
    probe.critic_datasets=list(dict.fromkeys(args.critic_datasets+args.datasets))
    if name not in args.critic_datasets: probe.critic_per_class=1
    data=resolve_dataset(name,overrides,probe)
    meta=data["metadata"]
    if name not in args.critic_datasets: meta["critic_indices"]=[]
    if "fresh_training_provenance" in overrides.get(name,{}):
        meta["fresh_training_provenance"]=overrides[name]["fresh_training_provenance"]
        meta["held_out_status_basis"]="Freshly initialized emotion heads/generic pretrained backbone; new content-grouped split; test never supplied to training or checkpoint selection. Not a new external corpus."
    if args.require_heldout and meta["eval_role"]!="held_out_test":
        raise ValueError(f"{name} has only checkpoint-selection validation data. Supply a genuinely unused eval_csv or use --fresh-heldout.")
    if name in args.datasets:
        meta["selected_evaluation_indices"]=sample_up_to(data["evaluation"].labels,args.eval_per_class,args.eval_seed)
        meta["selected_training_by_seed"]={str(seed):sample_up_to(data["train"].labels,args.train_per_class,seed) for seed in args.seeds}
        meta["selected_training_indices"]=sorted(set(i for ids in meta["selected_training_by_seed"].values() for i in ids))
        meta["training_counts_by_seed"]={seed:np.bincount(data["train"].labels[ids],minlength=len(data["info"].class_names)).tolist()
                                         for seed,ids in meta["selected_training_by_seed"].items()}
        meta["evaluation_class_counts"]=np.bincount(data["evaluation"].labels[meta["selected_evaluation_indices"]],minlength=len(data["info"].class_names)).tolist()
    paths=[data["train"].paths[i] for i in meta["selected_training_indices"]]
    paths += [data["evaluation"].paths[i] for i in sorted(set(meta["selected_evaluation_indices"]+meta["critic_indices"]))]
    missing=[p for p in paths if not Path(p).is_file()]
    if missing: raise FileNotFoundError(f"{name}: {len(missing)} required images missing; {missing[:3]}")
    meta["selected_file_metadata_sha256"]=fingerprint([(p,Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in paths])
    return data


def import_critic_predictions(source,data,variant,directory,args):
    """Explicit reuse, never silently substitute a pilot or changed checkpoint."""
    manifest=json.loads((source/"manifest.json").read_text())["protocol"]
    prior=manifest["datasets"][data["info"].name]
    current=data["metadata"]
    if prior["checkpoints"][variant]["sha256"]!=current["checkpoints"][variant]["sha256"]:
        raise ValueError("Cannot reuse critic predictions from a different checkpoint")
    if prior["manifests"]["evaluation"]["sha256"]!=current["manifests"]["evaluation"]["sha256"] or prior["eval_role"]!=current["eval_role"]:
        raise ValueError("Cannot reuse predictions from a different split or split role")
    for key in ("backbone","image_size"):
        if manifest["settings"][key]!=getattr(args,key): raise ValueError("Critic preprocessing differs")
    old=source/data["info"].name/"critic_evaluation"/variant
    if not (old/"COMPLETE.json").is_file(): raise ValueError("Source critic stage is not complete")
    with np.load(old/"predictions.npz",allow_pickle=False) as saved:
        indices=saved["indices"].tolist()
        if indices!=current["critic_indices"]: raise ValueError("Source critic prediction indices differ: cannot reuse pilot predictions for a full split")
        if saved["class_names"].tolist()!=data["info"].class_names: raise ValueError("Label order differs")
        if not np.array_equal(saved["labels"],data["evaluation"].labels[indices]): raise ValueError("Labels differ")
        if not np.isfinite(saved["logits"]).all(): raise ValueError("Non-finite cached logits")
        for start in range(0,len(indices),args.batch_size):
            write_npz(directory/"batches"/f"{start:07d}.npz",indices=indices[start:start+args.batch_size],logits=saved["logits"][start:start+args.batch_size])
    write_json(directory/"reused_predictions.json",dict(source=str(old.resolve()),source_signature=json.loads((source/"manifest.json").read_text())["signature"],
                limitation="Explicit user reuse assumes image files have not changed since the source run; checkpoint/split hashes, labels and preprocessing are checked."))


def execute(args):
    import torch
    from .revision_evaluation.runtime import load_critic,QualityModels
    from .revision_evaluation.stages import critic_stage,prototype_stage,load_palettes
    from .revision_evaluation.comprehensive_utils import SelectedImages,content_overlap_audit,fit_chroma_prior
    from .revision_evaluation.comprehensive_stages import expanded_transfer,expanded_counterfactuals,summarize_transfer

    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; use an allocated GPU node")
    if args.quality=="full" and set(args.stages)&{"transfers","counterfactuals"} and importlib.util.find_spec("lpips") is None:
        raise RuntimeError("Install lpips==0.1.4 in the current environment first")
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/".comprehensive.lock").open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError("Another process is using this run directory") from error
        overrides=json.loads(args.paths_json.read_text()) if args.paths_json else {}
        if args.fresh_heldout:
            if args.preflight_only:
                raise ValueError("Fresh training is an execution step; use run_revision_retrain --prepare-only to inspect new splits without training")
            from .revision_evaluation.fresh_training import prepare_and_train
            for name in (n for n in dict.fromkeys(args.datasets+args.critic_datasets) if n in {"emotion6","dvisa"}):
                replacement=prepare_and_train(name,overrides.get(name,{}),args,args.output_dir/"fresh_training"/name)
                overrides[name]=replacement
        datasets={name:setup_dataset(name,overrides,args) for name in dict.fromkeys(args.datasets+args.critic_datasets)}
        versions={}
        for package in ("torch","torchvision","numpy","scipy","scikit-learn","scikit-image","Pillow","matplotlib","lpips"):
            try: versions[package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError: versions[package]="not installed"
        protocol=dict(schema="cviu_revision_comprehensive_v2",settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in {"output_dir","preflight_only","stages","reuse_critic_from"}},
                      datasets={name:d["metadata"] for name,d in datasets.items()},code_sha256=code_hash(),versions=versions,python=sys.version,
                      device_name=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else args.device,
                      limitations=["No human perceptual causality or naturalness study is performed by this script.",
                                   "Existing Emotion6/D-ViSA checkpoints remain validation-only unless fresh checkpoints or genuinely unused test data are supplied.",
                                   "Palette-seed repeats are not independently retrained-critic repeats.",
                                   "Training chroma support, LPIPS and DINO are computational proxies, not perceptual ground truth."])
        signature=fingerprint(protocol)
        manifest=args.output_dir/"manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["signature"]!=signature: raise ValueError("Protocol changed; choose a fresh output directory")
        else:
            unexpected=[p.name for p in args.output_dir.iterdir() if p.name not in {".comprehensive.lock","fresh_training"}]
            if unexpected: raise FileExistsError(f"Nonempty unrecognised run directory: {unexpected}")
            write_json(manifest,dict(signature=signature,protocol=protocol))
        for name,data in datasets.items():
            n=len(data["metadata"]["selected_evaluation_indices"])
            comparisons=n*(len(data["info"].class_names)-1)*16*len(args.seeds)
            print(f"{name}: {data['metadata']['eval_role']}; {n} source images; {comparisons} generated factorial outputs across seeds (before identities); {len(args.evaluators)} scoring critics",flush=True)
        if args.preflight_only:
            print("Preflight complete. No models run. Full workload may exceed the remaining deadline.",flush=True); return
        status=dict(state="running",signature=signature,completed=[])
        status_path=args.output_dir/"RUN_STATUS.json"
        def stage(name,directory,action):
            marker=directory/"COMPLETE.json"
            if marker.exists():
                record=json.loads(marker.read_text())
                if record["signature"]!=signature: raise ValueError("Invalid stage signature")
                print(f"Reusing {name}",flush=True)
            else:
                status["current_stage"]=name; write_json(status_path,status)
                started=time.perf_counter(); action()
                record=dict(stage=name,signature=signature,elapsed_seconds_this_invocation=time.perf_counter()-started)
                write_json(marker,record)
            status["completed"].append(record); write_json(status_path,status)
        quality=None
        try:
            if "critic" in args.stages:
                for name in args.critic_datasets:
                    data=datasets[name]
                    for variant in args.variants:
                        directory=args.output_dir/name/"critic_evaluation"/variant
                        def action(data=data,variant=variant,directory=directory):
                            if args.reuse_critic_from:
                                import_critic_predictions(args.reuse_critic_from,data,variant,directory,args)
                                report=critic_stage(data,None,variant,directory,args)
                                source_report=json.loads((args.reuse_critic_from/data["info"].name/"critic_evaluation"/variant/"summary.json").read_text())
                                report["architecture"]=source_report["architecture"]
                                report["inference_reused"]=True
                                write_json(directory/"summary.json",report)
                            else:
                                model,_=load_critic(data["metadata"]["checkpoints"][variant],args,len(data["info"].class_names))
                                critic_stage(data,model,variant,directory,args)
                        stage(f"{name}/critic/{variant}",directory,action)
            for name in args.datasets:
                if not set(args.stages)&{"prototypes","transfers","counterfactuals"}: continue
                data=datasets[name]; root=args.output_dir/name
                stage(f"{name}/content_audit",root/"content_audit",lambda:content_overlap_audit(data,list(range(len(data["train"]))),
                    sorted(set(data["metadata"]["selected_evaluation_indices"]+data["metadata"]["critic_indices"])),root/"content_audit"))
                requested_folders=[]
                for seed in args.seeds:
                    if "prototypes" in args.stages: requested_folders.append((f"{name}/{seed}/prototypes",root/"seeds"/str(seed)/"prototypes"))
                    if "transfers" in args.stages: requested_folders.append((f"{name}/{seed}/transfers",root/"seeds"/str(seed)/"factorial_quality"))
                if "transfers" in args.stages: requested_folders.append((f"{name}/paired_seed_summary",root/"aggregate"))
                if "counterfactuals" in args.stages: requested_folders.append((f"{name}/counterfactuals",root/"counterfactuals"))
                if all((folder/"COMPLETE.json").is_file() for _,folder in requested_folders):
                    for label,folder in requested_folders: stage(label,folder,lambda:None)
                    continue
                models={}; cfg=None
                for evaluator in args.evaluators:
                    models[evaluator],configuration=load_critic(data["metadata"]["checkpoints"][evaluator],args,len(data["info"].class_names))
                    if evaluator==args.critic_variant: cfg=configuration
                if set(args.stages)&{"transfers","counterfactuals"} and quality is None: quality=QualityModels(args)
                prior_ids=data["metadata"]["selected_training_by_seed"][str(args.seeds[0])]
                prior=fit_chroma_prior(data["train"],prior_ids,args.image_size,root/"colour_support"/"prior.npz")
                all_rows=[]
                for seed in args.seeds:
                    current=copy.copy(args); current.seed=seed
                    selected=data["metadata"]["selected_training_by_seed"][str(seed)]
                    subset=SelectedImages(data["train"],selected)
                    current.train_per_class=max(np.bincount(subset.labels).tolist())
                    seeded=dict(data,train=subset)
                    folder=root/"seeds"/str(seed)
                    write_json(folder/"selection.json",dict(canonical_training_indices=selected,
                               fixed_evaluation_indices=data["metadata"]["selected_evaluation_indices"],
                               prototype_index_mapping="Builder source indices refer to slots in canonical_training_indices"))
                    if "prototypes" in args.stages:
                        stage(f"{name}/{seed}/prototypes",folder/"prototypes",lambda:prototype_stage(seeded,models[args.critic_variant],cfg,folder/"prototypes",current))
                    if "transfers" in args.stages:
                        def transfer_action():
                            if not (folder/"prototypes"/"COMPLETE.json").exists(): raise ValueError("Complete prototypes first")
                            palettes=load_palettes(seeded,folder/"prototypes")
                            expanded_transfer(data,models,palettes,quality,prior,folder/"factorial_quality",current)
                        stage(f"{name}/{seed}/transfers",folder/"factorial_quality",transfer_action)
                        all_rows.extend(row for path in sorted((folder/"factorial_quality"/"images").glob("*.json")) for row in json.loads(path.read_text()))
                if "transfers" in args.stages:
                    stage(f"{name}/paired_seed_summary",root/"aggregate",lambda:write_json(root/"aggregate"/"summary.json",summarize_transfer(all_rows,args)))
                if "counterfactuals" in args.stages:
                    stage(f"{name}/counterfactuals",root/"counterfactuals",lambda:expanded_counterfactuals(data,models,quality,prior,root/"counterfactuals",args))
                del models
                if args.device.startswith("cuda"): torch.cuda.empty_cache()
            status.update(state="completed_requested_stages",current_stage=None,
                          scientific_caution="Implementation and execution are not a guarantee of favourable results or full reviewer resolution.")
            write_json(status_path,status)
            write_json(args.output_dir/"review_coverage.json",dict(computational_stages_completed=args.stages,
                validation_only_datasets=[n for n,d in datasets.items() if d["metadata"]["eval_role"]!="held_out_test"],
                human_naturalness_ratings="not collected",human_perceptual_causality="not tested; do not claim",manuscript="not edited by runner"))
        except (Exception,KeyboardInterrupt) as error:
            status.update(state="failed_resumable",error=str(error),traceback=traceback.format_exc()); write_json(status_path,status); raise


def main(argv=None):
    execute(resolve_args(build_parser().parse_args(argv)))


if __name__=="__main__": main()
