import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_MODEL_PATH = Path("/cache/output/qwen_coc_new_run/checkpoint-550")
DEFAULT_DATASET_PATH = Path("/cache/output/qwen_vqa_after_train_traj/swift_data/navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl")
DEFAULT_OUTPUT_PATH = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/image_token_k_sweep.json")
DEFAULT_LOG_DIR = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/parallel_k_sweep_logs")


def default_k_values() -> List[int]:
	return [10, 50, 100, 150, 200, *range(300, 2001, 100)]


def parse_k_values(raw_value: str) -> List[int]:
	if not raw_value:
		return default_k_values()
	return [int(part.strip()) for part in raw_value.split(",") if part.strip()]


def parse_device_indices(raw_value: str) -> List[int]:
	values = [int(part.strip()) for part in raw_value.split(",") if part.strip()]
	if not values:
		raise ValueError("--device-indices must contain at least one device index.")
	return values


def chunk_round_robin(values: List[int], chunk_count: int) -> List[List[int]]:
	chunks = [[] for _ in range(chunk_count)]
	for index, value in enumerate(values):
		chunks[index % chunk_count].append(value)
	return [chunk for chunk in chunks if chunk]


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run image-token K sweep in parallel across multiple NPUs.")
	parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local Qwen2.5-VL checkpoint path.")
	parser.add_argument("--dataset-path", default=str(DEFAULT_DATASET_PATH), help="Dataset path.")
	parser.add_argument("--n-samples", "--n-sample", dest="n_samples", type=int, default=10, help="Samples per K.")
	parser.add_argument("--sample-index", type=int, default=0, help="0-based start sample index.")
	parser.add_argument("--warmup-samples", type=int, default=1, help="Warmup samples per worker.")
	parser.add_argument("--warmup-k", type=int, default=1000, help="Warmup K per worker.")
	parser.add_argument("--k-values", default="", help="Comma-separated K list. Empty uses the default sweep.")
	parser.add_argument("--device-indices", default="0,1,2,3,4,5,6,7", help="Comma-separated NPU device indices.")
	parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generated tokens.")
	parser.add_argument("--waypoint-count", type=int, default=8, help="Expected trajectory waypoint count.")
	parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"], help="Model dtype.")
	parser.add_argument("--attn-implementation", default="sdpa", help="Attention implementation.")
	parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH), help="Merged JSON output path.")
	parser.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR), help="Worker log directory.")
	return parser.parse_args()


def launch_worker(
	args: argparse.Namespace,
	worker_id: int,
	device_index: int,
	k_values: List[int],
	output_path: Path,
	log_path: Path,
) -> subprocess.Popen:
	command = [
		sys.executable,
		str(Path(__file__).with_name("sweep_image_token_k.py")),
		"--model-path",
		args.model_path,
		"--dataset-path",
		args.dataset_path,
		"--sample-index",
		str(args.sample_index),
		"--n-samples",
		str(args.n_samples),
		"--warmup-samples",
		str(args.warmup_samples),
		"--warmup-k",
		str(args.warmup_k),
		"--k-values",
		",".join(str(value) for value in k_values),
		"--max-new-tokens",
		str(args.max_new_tokens),
		"--waypoint-count",
		str(args.waypoint_count),
		"--device",
		"npu",
		"--device-index",
		str(device_index),
		"--dtype",
		args.dtype,
		"--attn-implementation",
		args.attn_implementation,
		"--output-path",
		str(output_path),
		"--resume",
	]
	log_handle = log_path.open("w", encoding="utf-8")
	process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT)
	setattr(process, "_codex_log_handle", log_handle)
	print(
		f"=== launched worker {worker_id} on npu:{device_index} with K values {k_values}; "
		f"output={output_path} log={log_path} pid={process.pid} ==="
	)
	return process


def load_worker_result(path: Path) -> Dict[str, Any]:
	with path.open("r", encoding="utf-8") as handle:
		return json.load(handle)


def merge_worker_results(args: argparse.Namespace, worker_results: List[Dict[str, Any]], total_wall_seconds: float) -> Dict[str, Any]:
	configs = []
	for result in worker_results:
		configs.extend(result.get("configs", []))
	configs.sort(key=lambda item: int(item["image_token_k"]))
	expected_k_values = parse_k_values(args.k_values)
	found_k_values = [int(item["image_token_k"]) for item in configs]
	if found_k_values != expected_k_values:
		raise RuntimeError(f"Merged K values do not match expectation. expected={expected_k_values}, found={found_k_values}")
	return {
		"status": "ok",
		"engine": "transformers",
		"strategy": "kmeans_image_token_pruning_sweep_parallel",
		"parallel_worker_count": len(worker_results),
		"model_path": args.model_path,
		"dataset_path": args.dataset_path,
		"sample_index_start": args.sample_index,
		"n_samples_requested": args.n_samples,
		"n_samples_evaluated_per_k": worker_results[0].get("n_samples_evaluated_per_k"),
		"k_values": expected_k_values,
		"worker_device_indices": parse_device_indices(args.device_indices)[: len(worker_results)],
		"warmup_k": args.warmup_k,
		"warmup_samples_per_worker": args.warmup_samples,
		"dtype": args.dtype,
		"attn_implementation": args.attn_implementation,
		"max_new_tokens": args.max_new_tokens,
		"waypoint_count": args.waypoint_count,
		"total_wall_seconds": round(total_wall_seconds, 6),
		"worker_results": [
			{
				"device": result.get("device"),
				"device_index": result.get("device_index"),
				"model_load_seconds": result.get("model_load_seconds"),
				"warmup_summary": result.get("warmup_summary"),
				"k_values": [item["image_token_k"] for item in result.get("configs", [])],
			}
			for result in worker_results
		],
		"configs": configs,
	}


def main() -> None:
	args = parse_args()
	k_values = parse_k_values(args.k_values)
	device_indices = parse_device_indices(args.device_indices)
	k_chunks = chunk_round_robin(k_values, len(device_indices))
	log_dir = Path(args.log_dir).expanduser()
	log_dir.mkdir(parents=True, exist_ok=True)
	output_path = Path(args.output_path).expanduser()
	output_path.parent.mkdir(parents=True, exist_ok=True)
	start_time = time.perf_counter()

	workers = []
	worker_output_paths = []
	for worker_id, k_chunk in enumerate(k_chunks):
		device_index = device_indices[worker_id]
		worker_output_path = output_path.with_name(f"{output_path.stem}.worker{worker_id}.json")
		log_path = log_dir / f"worker_{worker_id}_npu{device_index}.log"
		worker_output_paths.append(worker_output_path)
		workers.append(launch_worker(args, worker_id, device_index, k_chunk, worker_output_path, log_path))

	return_codes = []
	for process in workers:
		return_codes.append(process.wait())
		log_handle = getattr(process, "_codex_log_handle", None)
		if log_handle is not None:
			log_handle.close()

	if any(code != 0 for code in return_codes):
		raise RuntimeError(f"At least one worker failed. return_codes={return_codes}")

	worker_results = [load_worker_result(path) for path in worker_output_paths]
	merged_result = merge_worker_results(args, worker_results, total_wall_seconds=time.perf_counter() - start_time)
	with output_path.open("w", encoding="utf-8") as handle:
		json.dump(merged_result, handle, ensure_ascii=False, indent=2)
		handle.write("\n")

	rows = [
		{
			"k": item["image_token_k"],
			"avg_generate_seconds": item["summary"].get("avg_generate_elapsed_seconds"),
			"ade": item.get("ade"),
			"fde": item.get("fde"),
		}
		for item in merged_result["configs"]
	]
	print(json.dumps({"status": merged_result["status"], "rows": rows}, ensure_ascii=False, indent=2))
	print(f"=== merged sweep result written: {output_path} ===")


if __name__ == "__main__":
	main()
