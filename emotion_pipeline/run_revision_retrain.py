"""Prepare fresh held-out splits and train new Emotion6/D-ViSA critic variants.

Uses generic pretrained DINO, NEVER an existing emotion checkpoint. Existing
checkpoints, datasets and manifests are untouched. An incomplete variant is
retrained from initialisation on resume; completed variants are hash-verified.
"""
import json
import fcntl

from .run_revision_comprehensive import build_parser as comprehensive_parser,resolve_args


def build_parser():
    parser=comprehensive_parser()
    parser.description=__doc__
    parser.set_defaults(datasets=["emotion6","dvisa"],critic_datasets=["emotion6","dvisa"])
    parser.add_argument("--prepare-only",action="store_true",help="Create/audit splits only; do not load or train models")
    return parser


def main(argv=None):
    import torch
    from .revision_evaluation.fresh_training import prepare_and_train
    from .revision_evaluation.core import write_json
    args=resolve_args(build_parser().parse_args(argv))
    torch.set_num_threads(args.threads)
    if not args.prepare_only and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Fresh training requires your GPU allocation")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/".training.lock").open("a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error: raise RuntimeError("Another trainer uses this output directory") from error
        overrides=json.loads(args.paths_json.read_text()) if args.paths_json else {}
        results={}
        for name in args.datasets:
            results[name]=prepare_and_train(name,overrides.get(name,{}),args,args.output_dir/name,args.prepare_only)
        write_json(args.output_dir/("prepared_splits.json" if args.prepare_only else "evaluation_paths.json"),results)


if __name__=="__main__": main()
