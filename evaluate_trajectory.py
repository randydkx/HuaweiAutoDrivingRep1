import argparse
from pathlib import Path

from vqa_swift import (
    TrainConfig,
    export_trajectory_evaluations,
    get_output_paths,
    load_log_history_rows,
    prepare_datasets,
    resolve_optional_path,
)


def build_config(args: argparse.Namespace) -> TrainConfig:
    config = TrainConfig()
    config.output_dir = resolve_optional_path(args.output_dir)
    config.task_name = args.task_name.strip().lower()
    config.train_jsonl_path = resolve_optional_path(args.train_jsonl_path)
    config.model_path = resolve_optional_path(args.model_path)
    config.attn_implementation = args.attn_implementation
    config.waypoint_count = args.waypoint_count
    config.max_evaluation_examples = args.max_evaluation_examples
    config.trajectory_eval_max_samples = args.trajectory_eval_max_samples
    if args.trajectory_eval_jsonl_path:
        config.trajectory_eval_jsonl_path = resolve_optional_path(args.trajectory_eval_jsonl_path)
    if args.trajectory_eval_source_path:
        config.trajectory_eval_source_path = resolve_optional_path(args.trajectory_eval_source_path)
    if args.train_split_path:
        config.train_split_path = resolve_optional_path(args.train_split_path)
    if args.eval_split_path:
        config.eval_split_path = resolve_optional_path(args.eval_split_path)
    if args.dataset_name:
        config.dataset_name = args.dataset_name
    config.split_mode = args.split_mode
    config.split_interval = args.split_interval
    config.trajectory_eval_split_interval = args.trajectory_eval_split_interval
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trajectory ADE/FDE evaluation for an existing ms-swift output directory")
    parser.add_argument("--output-dir", required=True, help="Training output directory containing checkpoints and logs")
    parser.add_argument("--train-jsonl-path", required=True, help="Source training JSONL/JSON used to infer prepared split paths")
    parser.add_argument("--model-path", default="/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--task-name", default="vqa", choices=["vqa", "coc", "traj", "trajectory"])
    parser.add_argument("--dataset-name", default="")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--waypoint-count", type=int, default=8)
    parser.add_argument("--split-mode", default="interval", choices=["interval", "random"])
    parser.add_argument("--split-interval", type=int, default=500)
    parser.add_argument("--trajectory-eval-split-interval", type=int, default=500)
    parser.add_argument("--max-evaluation-examples", type=int, default=2000)
    parser.add_argument("--trajectory-eval-max-samples", type=int, default=0)
    parser.add_argument("--trajectory-eval-jsonl-path", default="")
    parser.add_argument("--trajectory-eval-source-path", default="")
    parser.add_argument("--train-split-path", default="")
    parser.add_argument("--eval-split-path", default="")
    parser.add_argument("--prepare-missing", action="store_true", help="Prepare missing split files before evaluation")
    parser.add_argument("--force-prepare", action="store_true", help="Force regeneration of split files before evaluation")
    parser.add_argument("--run-name", default="")
    args = parser.parse_args()

    config = build_config(args)
    if args.prepare_missing or args.force_prepare:
        prepare_datasets(config, force=args.force_prepare)

    logging_path = Path(config.output_dir) / "logging.jsonl"
    summary_row = None
    if logging_path.exists() and logging_path.stat().st_size > 0:
        _, summary_row = load_log_history_rows(logging_path)

    prepared_paths = get_output_paths(config)
    run_name = args.run_name or Path(config.output_dir).name
    export_trajectory_evaluations(config, run_name, prepared_paths, summary_row)


if __name__ == "__main__":
    main()
