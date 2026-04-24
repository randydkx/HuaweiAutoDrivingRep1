import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from infer_fast import (
	DEFAULT_OUTPUT_PATH,
	build_multi_sample_summary,
	empty_device_cache,
	load_model_and_processor,
	load_records,
	resolve_dataset_path,
	resolve_device,
	run_loaded_model_sample,
)


DEFAULT_MODEL_PATH = Path("/cache/output/qwen_coc_new_run/checkpoint-550")
DEFAULT_DATASET_PATH = Path("/cache/output/qwen_vqa_after_train_traj/swift_data/navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl")
DEFAULT_OUTPUT_SWEEP_PATH = DEFAULT_OUTPUT_PATH.parent / "image_token_k_sweep.json"


def default_k_values() -> List[int]:
	return [10, 50, 100, 150, 200, *range(300, 2001, 100)]


def parse_k_values(raw_value: str) -> List[int]:
	if not raw_value:
		return default_k_values()
	values = []
	for part in raw_value.split(","):
		part = part.strip()
		if part:
			values.append(int(part))
	if not values:
		raise ValueError("--k-values did not contain any integer values.")
	return values


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Sweep k-means image-token K values with one loaded Qwen2.5-VL model.")
	parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local Qwen2.5-VL checkpoint path.")
	parser.add_argument("--dataset-path", default=str(DEFAULT_DATASET_PATH), help="Dataset path.")
	parser.add_argument("--sample-index", type=int, default=0, help="0-based start sample index.")
	parser.add_argument("--n-samples", "--n-sample", dest="n_samples", type=int, default=10, help="Samples per K.")
	parser.add_argument("--warmup-samples", type=int, default=1, help="Warmup samples before recording K timings.")
	parser.add_argument("--warmup-k", type=int, default=1000, help="K used for warmup samples.")
	parser.add_argument("--k-values", default="", help="Comma-separated K list. Empty uses 10,50,100,150,200,300..2000.")
	parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generated tokens.")
	parser.add_argument("--waypoint-count", type=int, default=8, help="Expected trajectory waypoint count.")
	parser.add_argument("--device", default="npu", choices=["auto", "npu", "cuda", "cpu"], help="Execution device.")
	parser.add_argument("--device-index", type=int, default=0, help="Accelerator index used for this sweep worker.")
	parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="Model dtype.")
	parser.add_argument("--attn-implementation", default="sdpa", help="Attention implementation.")
	parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_SWEEP_PATH), help="Sweep JSON output path.")
	parser.add_argument("--resume", action="store_true", help="Resume from an existing sweep JSON if present.")
	return parser.parse_args()


def write_json(path: Path, payload: Dict[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(payload, handle, ensure_ascii=False, indent=2)
		handle.write("\n")


def load_existing_output(path: Path) -> Dict[str, Any]:
	if not path.is_file():
		return {}
	with path.open("r", encoding="utf-8") as handle:
		return json.load(handle)


def set_model_k(model, image_token_k: int) -> None:
	base_model = getattr(model, "model", model)
	setattr(base_model, "_image_token_kmeans_clusters", int(image_token_k))


def run_warmup(
	args: argparse.Namespace,
	device,
	dataset_path: Path,
	selected_records,
	model,
	processor,
) -> List[Dict[str, Any]]:
	warmup_results = []
	if args.warmup_samples <= 0:
		return warmup_results
	set_model_k(model, args.warmup_k)
	args.image_token_k = args.warmup_k
	args.disable_image_token_compression = False
	for selected_index, record in selected_records[: args.warmup_samples]:
		warmup_results.append(
			run_loaded_model_sample(
				args=args,
				device=device,
				dataset_path=dataset_path,
				sample_index=selected_index,
				record=record,
				model=model,
				processor=processor,
			)
		)
	empty_device_cache(device)
	return warmup_results


def run_one_k(
	args: argparse.Namespace,
	device,
	dataset_path: Path,
	selected_records,
	model,
	processor,
	image_token_k: int,
) -> Dict[str, Any]:
	set_model_k(model, image_token_k)
	args.image_token_k = image_token_k
	args.disable_image_token_compression = False
	sample_results = []
	start_time = time.perf_counter()
	for selected_index, record in selected_records:
		sample_results.append(
			run_loaded_model_sample(
				args=args,
				device=device,
				dataset_path=dataset_path,
				sample_index=selected_index,
				record=record,
				model=model,
				processor=processor,
			)
		)
	evaluation_wall_seconds = time.perf_counter() - start_time
	summary = build_multi_sample_summary(sample_results, args.waypoint_count)
	return {
		"image_token_k": int(image_token_k),
		"n_samples_evaluated": len(sample_results),
		"evaluation_wall_seconds": round(evaluation_wall_seconds, 6),
		"summary": summary,
		"ade": summary.get("trajectory_ade"),
		"fde": summary.get("trajectory_fde"),
		"samples": sample_results,
	}


def run_sweep(args: argparse.Namespace, output_path: Path) -> Dict[str, Any]:
	total_start_time = time.perf_counter()
	k_values = parse_k_values(args.k_values)
	args.quantization = "none"
	args.disable_image_token_compression = False
	args.image_token_k = args.warmup_k
	dataset_path = resolve_dataset_path(args.dataset_path)
	selected_records = load_records(dataset_path, args.sample_index, args.n_samples)
	device = resolve_device(args.device, args.device_index)
	existing_output = load_existing_output(output_path) if args.resume else {}
	completed_configs = list(existing_output.get("configs", [])) if existing_output else []
	completed_k_values = {int(item["image_token_k"]) for item in completed_configs}
	load_start_time = time.perf_counter()
	model, processor = load_model_and_processor(args, device)
	model_load_seconds = time.perf_counter() - load_start_time
	result: Dict[str, Any] = {
		"status": "running",
		"engine": "transformers",
		"strategy": "kmeans_image_token_pruning_sweep",
		"model_path": args.model_path,
		"dataset_path": str(dataset_path),
		"sample_index_start": args.sample_index,
		"n_samples_requested": args.n_samples,
		"n_samples_evaluated_per_k": len(selected_records),
		"k_values": k_values,
		"warmup_k": args.warmup_k,
		"warmup_samples": 0,
		"device": str(device),
		"device_index": args.device_index,
		"dtype": args.dtype,
		"attn_implementation": args.attn_implementation,
		"max_new_tokens": args.max_new_tokens,
		"waypoint_count": args.waypoint_count,
		"model_load_seconds": round(model_load_seconds, 6),
		"total_wall_seconds": None,
		"warmup_summary": existing_output.get("warmup_summary", {}) if existing_output else {},
		"configs": completed_configs,
	}
	try:
		if not result["warmup_summary"] and args.warmup_samples > 0:
			warmup_results = run_warmup(args, device, dataset_path, selected_records, model, processor)
			result["warmup_samples"] = len(warmup_results)
			result["warmup_summary"] = build_multi_sample_summary(warmup_results, args.waypoint_count) if warmup_results else {}
			write_json(output_path, result)
		else:
			result["warmup_samples"] = int(existing_output.get("warmup_samples", 0)) if existing_output else 0
		for image_token_k in k_values:
			if image_token_k in completed_k_values:
				print(f"=== skipping completed image_token_k={image_token_k} ===")
				continue
			print(f"=== sweeping image_token_k={image_token_k} ===")
			result["configs"].append(run_one_k(args, device, dataset_path, selected_records, model, processor, image_token_k))
			write_json(output_path, result)
		result["status"] = "ok"
		result["total_wall_seconds"] = round(time.perf_counter() - total_start_time, 6)
		write_json(output_path, result)
		return result
	finally:
		del model
		empty_device_cache(device)


def main() -> None:
	args = parse_args()
	output_path = Path(args.output_path).expanduser()
	result = run_sweep(args, output_path)
	summary_rows = [
		{
			"k": item["image_token_k"],
			"avg_generate_seconds": item["summary"].get("avg_generate_elapsed_seconds"),
			"ade": item.get("ade"),
			"fde": item.get("fde"),
		}
		for item in result.get("configs", [])
	]
	print(json.dumps({"status": result.get("status"), "rows": summary_rows}, ensure_ascii=False, indent=2))
	print(f"=== sweep result written: {output_path} ===")


if __name__ == "__main__":
	main()
