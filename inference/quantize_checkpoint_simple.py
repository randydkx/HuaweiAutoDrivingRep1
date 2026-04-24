import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


DEFAULT_SOURCE_MODEL_PATH = Path("/cache/output/qwen_coc_new_run/checkpoint-550")
DEFAULT_OUTPUT_MODEL_PATH = Path("/cache/output/qwen_coc_new_run/checkpoint-550-w8a16-fakequant")
METADATA_NAME = "simple_quant_metadata.json"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Create a simple fake-quantized Qwen checkpoint for capability tests.")
	parser.add_argument("--source-model-path", default=str(DEFAULT_SOURCE_MODEL_PATH), help="Input HF checkpoint path.")
	parser.add_argument("--output-model-path", default=str(DEFAULT_OUTPUT_MODEL_PATH), help="Output checkpoint path.")
	parser.add_argument(
		"--target-dtype",
		default="bfloat16",
		choices=["bfloat16", "float16", "float32"],
		help="Floating dtype used after fake quant/dequant.",
	)
	parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output checkpoint.")
	return parser.parse_args()


def resolve_target_dtype(name: str) -> torch.dtype:
	if name == "float16":
		return torch.float16
	if name == "float32":
		return torch.float32
	return torch.bfloat16


def read_index(source_model_path: Path) -> Dict[str, Any]:
	index_path = source_model_path / "model.safetensors.index.json"
	if not index_path.is_file():
		return {}
	with index_path.open("r", encoding="utf-8") as handle:
		return json.load(handle)


def iter_shard_names(source_model_path: Path, index: Dict[str, Any]) -> List[str]:
	weight_map = index.get("weight_map")
	if isinstance(weight_map, dict) and weight_map:
		return sorted(set(str(name) for name in weight_map.values()))
	return sorted(path.name for path in source_model_path.glob("*.safetensors"))


def should_copy_metadata_file(path: Path) -> bool:
	if not path.is_file():
		return False
	if path.suffix == ".safetensors":
		return False
	if path.suffix in {".json", ".txt", ".jinja"}:
		return True
	return path.name in {"vocab.json", "merges.txt"}


def copy_metadata_files(source_model_path: Path, output_model_path: Path) -> None:
	for path in source_model_path.iterdir():
		if should_copy_metadata_file(path):
			shutil.copy2(path, output_model_path / path.name)


def should_quantize_tensor(name: str, tensor: torch.Tensor) -> bool:
	if not tensor.is_floating_point():
		return False
	if tensor.ndim < 2:
		return False
	if name.endswith(".bias"):
		return False
	return True


def fake_quantize_tensor(tensor: torch.Tensor, target_dtype: torch.dtype) -> Tuple[torch.Tensor, Dict[str, float]]:
	qmax = 127.0
	work = tensor.float()
	if work.numel() == 0:
		return work.to(target_dtype), {"max_abs_error": 0.0, "mean_abs_error": 0.0}
	if work.ndim >= 2:
		flat = work.reshape(work.shape[0], -1)
		scale = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
		dequant = (torch.round(flat / scale).clamp(-qmax, qmax) * scale).reshape_as(work)
	else:
		scale = work.abs().amax().clamp_min(1e-8) / qmax
		dequant = torch.round(work / scale).clamp(-qmax, qmax) * scale
	error = (work - dequant).abs()
	stats = {
		"max_abs_error": float(error.max().item()),
		"mean_abs_error": float(error.mean().item()),
	}
	return dequant.to(target_dtype), stats


def summarize_quantized_tensor(
	name: str,
	tensor: torch.Tensor,
	error_stats: Dict[str, float],
) -> Dict[str, Any]:
	return {
		"name": name,
		"shape": list(tensor.shape),
		"dtype": str(tensor.dtype),
		"numel": int(tensor.numel()),
		**error_stats,
	}


def update_aggregate_stats(aggregate: Dict[str, float], tensor_stats: Dict[str, Any]) -> None:
	numel = float(tensor_stats["numel"])
	aggregate["quantized_numel"] += numel
	aggregate["weighted_mean_abs_error_sum"] += float(tensor_stats["mean_abs_error"]) * numel
	aggregate["max_abs_error"] = max(aggregate["max_abs_error"], float(tensor_stats["max_abs_error"]))


def quantize_shard(
	source_shard_path: Path,
	output_shard_path: Path,
	target_dtype: torch.dtype,
) -> Tuple[List[Dict[str, Any]], int, int]:
	output_tensors: Dict[str, torch.Tensor] = {}
	quantized_stats: List[Dict[str, Any]] = []
	quantized_count = 0
	copied_count = 0
	with safe_open(source_shard_path, framework="pt", device="cpu") as handle:
		metadata = handle.metadata()
		for name in handle.keys():
			tensor = handle.get_tensor(name)
			if should_quantize_tensor(name, tensor):
				quantized_tensor, error_stats = fake_quantize_tensor(tensor, target_dtype)
				output_tensors[name] = quantized_tensor
				quantized_stats.append(summarize_quantized_tensor(name, tensor, error_stats))
				quantized_count += 1
			else:
				output_tensors[name] = tensor.to(target_dtype) if tensor.is_floating_point() else tensor
				copied_count += 1
	save_file(output_tensors, output_shard_path, metadata=metadata)
	return quantized_stats, quantized_count, copied_count


def ensure_output_dir(output_model_path: Path, overwrite: bool) -> None:
	if output_model_path.exists():
		if not overwrite:
			metadata_path = output_model_path / METADATA_NAME
			if metadata_path.is_file():
				return
			raise FileExistsError(f"Output path already exists without metadata: {output_model_path}")
		shutil.rmtree(output_model_path)
	output_model_path.mkdir(parents=True, exist_ok=True)


def existing_result(output_model_path: Path) -> Dict[str, Any]:
	metadata_path = output_model_path / METADATA_NAME
	if metadata_path.is_file():
		with metadata_path.open("r", encoding="utf-8") as handle:
			result = json.load(handle)
		result["status"] = "exists"
		return result
	return {}


def write_metadata(output_model_path: Path, metadata: Dict[str, Any]) -> None:
	metadata_path = output_model_path / METADATA_NAME
	with metadata_path.open("w", encoding="utf-8") as handle:
		json.dump(metadata, handle, ensure_ascii=False, indent=2)
		handle.write("\n")


def file_size_bytes(paths: Iterable[Path]) -> int:
	return sum(path.stat().st_size for path in paths if path.is_file())


def quantize_checkpoint(args: argparse.Namespace) -> Dict[str, Any]:
	source_model_path = Path(args.source_model_path).expanduser().resolve()
	output_model_path = Path(args.output_model_path).expanduser().resolve()
	if not source_model_path.is_dir():
		raise FileNotFoundError(f"Source model path does not exist: {source_model_path}")
	ensure_output_dir(output_model_path, args.overwrite)
	existing = existing_result(output_model_path)
	if existing and not args.overwrite:
		return existing

	start_time = time.perf_counter()
	target_dtype = resolve_target_dtype(args.target_dtype)
	index = read_index(source_model_path)
	shard_names = iter_shard_names(source_model_path, index)
	if not shard_names:
		raise FileNotFoundError(f"No safetensors shards found in {source_model_path}")
	copy_metadata_files(source_model_path, output_model_path)

	aggregate = {
		"quantized_numel": 0.0,
		"weighted_mean_abs_error_sum": 0.0,
		"max_abs_error": 0.0,
	}
	tensor_stats: List[Dict[str, Any]] = []
	quantized_tensor_count = 0
	copied_tensor_count = 0
	for shard_index, shard_name in enumerate(shard_names, start=1):
		source_shard_path = source_model_path / shard_name
		output_shard_path = output_model_path / shard_name
		print(f"=== quantizing shard {shard_index}/{len(shard_names)}: {source_shard_path} ===")
		shard_stats, shard_quantized_count, shard_copied_count = quantize_shard(
			source_shard_path=source_shard_path,
			output_shard_path=output_shard_path,
			target_dtype=target_dtype,
		)
		for item in shard_stats:
			update_aggregate_stats(aggregate, item)
		tensor_stats.extend(shard_stats)
		quantized_tensor_count += shard_quantized_count
		copied_tensor_count += shard_copied_count

	source_shard_paths = [source_model_path / name for name in shard_names]
	output_shard_paths = [output_model_path / name for name in shard_names]
	quantized_numel = int(aggregate["quantized_numel"])
	metadata = {
		"status": "ok",
		"method": "fake_quant_dequant",
		"description": "Symmetric per-output-channel int8 weight fake quantization followed by dequantization to keep the checkpoint HF/NPU loadable.",
		"source_model_path": str(source_model_path),
		"output_model_path": str(output_model_path),
		"target_dtype": args.target_dtype,
		"quantized_bits": 8,
		"quantized_tensor_count": quantized_tensor_count,
		"copied_tensor_count": copied_tensor_count,
		"quantized_numel": quantized_numel,
		"estimated_int8_weight_bytes": quantized_numel,
		"source_safetensors_bytes": file_size_bytes(source_shard_paths),
		"output_safetensors_bytes": file_size_bytes(output_shard_paths),
		"mean_abs_error": (
			aggregate["weighted_mean_abs_error_sum"] / aggregate["quantized_numel"]
			if aggregate["quantized_numel"] > 0
			else 0.0
		),
		"max_abs_error": aggregate["max_abs_error"],
		"elapsed_seconds": round(time.perf_counter() - start_time, 6),
		"shards": shard_names,
		"tensor_stats": tensor_stats,
	}
	write_metadata(output_model_path, metadata)
	return metadata


def main() -> None:
	args = parse_args()
	result = quantize_checkpoint(args)
	print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
	main()
