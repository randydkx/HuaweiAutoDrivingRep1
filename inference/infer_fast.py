import argparse
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


WORK_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (WORK_ROOT, REPO_ROOT):
	if str(candidate) not in sys.path:
		sys.path.insert(0, str(candidate))


LOCAL_MODELING_PATH = Path(__file__).resolve().with_name("modeling_qwen2_5_vl.py")
QWEN_MODELING_MODULE_NAME = "transformers.models.qwen2_5_vl.modeling_qwen2_5_vl"
DEFAULT_REQUESTED_DATASET = Path("/cache/output/qwen_vqa_after_train_traj/swift_data/navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl")
DEFAULT_FALLBACK_DATASET = Path("/home/ma-user/work/data/navsim_traj_85k.eval.jsonl")
DEFAULT_OUTPUT_PATH = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/single_sample_result.json")


def install_local_qwen_modeling() -> None:
	package = importlib.import_module("transformers.models.qwen2_5_vl")
	spec = importlib.util.spec_from_file_location(QWEN_MODELING_MODULE_NAME, LOCAL_MODELING_PATH)
	if spec is None or spec.loader is None:
		raise RuntimeError(f"Failed to load local Qwen modeling file: {LOCAL_MODELING_PATH}")
	module = importlib.util.module_from_spec(spec)
	sys.modules[QWEN_MODELING_MODULE_NAME] = module
	setattr(package, "modeling_qwen2_5_vl", module)
	spec.loader.exec_module(module)


install_local_qwen_modeling()

from transformers import AutoModelForImageTextToText, AutoProcessor

from qwen_VQA import vqa_swift
from qwen_VQA.navsim_data import iter_records, normalize_image_field


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run one Qwen2.5-VL-7B inference sample with local modeling patch.")
	parser.add_argument("--model-path", default=vqa_swift.DEFAULT_MODEL_PATH, help="Local Qwen2.5-VL model path.")
	parser.add_argument(
		"--dataset-path",
		default="",
		help="Dataset path. If empty, use navsim_traj_85k.eval.trajectory_eval.eval.jsonl when present, otherwise fall back to navsim_traj_85k.eval.jsonl.",
	)
	parser.add_argument("--sample-index", type=int, default=0, help="0-based sample index in the dataset.")
	parser.add_argument(
		"--n-samples",
		"--n-sample",
		dest="n_samples",
		type=int,
		default=1,
		help="Number of consecutive samples to evaluate starting from --sample-index.",
	)
	parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum generated tokens.")
	parser.add_argument(
		"--image-token-k",
		type=int,
		default=1000,
		help="Number of image tokens to keep after k-means compression. Use 0 to disable compression.",
	)
	parser.add_argument(
		"--disable-image-token-compression",
		action="store_true",
		help="Disable image-token compression and run the original full-token inference path.",
	)
	parser.add_argument(
		"--device",
		default="auto",
		choices=["auto", "npu", "cuda", "cpu"],
		help="Execution device. auto prefers NPU, then CUDA, then CPU.",
	)
	parser.add_argument(
		"--device-index",
		type=int,
		default=0,
		help="Accelerator index used when --device is npu/cuda or auto resolves to an accelerator.",
	)
	parser.add_argument(
		"--dtype",
		default="bfloat16",
		choices=["bfloat16", "float32"],
		help="Model dtype for loading.",
	)
	parser.add_argument(
		"--attn-implementation",
		default="sdpa",
		help="Attention implementation passed to from_pretrained.",
	)
	parser.add_argument(
		"--quantization",
		default="none",
		choices=["none", "w8a16-weight-only"],
		help="Optional runtime quantization module. w8a16-weight-only uses Ascend weight-quant matmul for Linear layers.",
	)
	parser.add_argument(
		"--output-path",
		default=str(DEFAULT_OUTPUT_PATH),
		help="Optional JSON output path for the single-sample inference result.",
	)
	parser.add_argument(
		"--waypoint-count",
		type=int,
		default=8,
		help="Expected trajectory waypoint count used for ADE/FDE metrics.",
	)
	return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
	if name == "float32":
		return torch.float32
	return torch.bfloat16


def resolve_device(name: str, device_index: int = 0) -> torch.device:
	if name == "npu":
		if not hasattr(torch, "npu") or not torch.npu.is_available():
			raise RuntimeError("Requested NPU device, but torch.npu is unavailable.")
		torch.npu.set_device(device_index)
		return torch.device(f"npu:{device_index}")
	if name == "cuda":
		if not torch.cuda.is_available():
			raise RuntimeError("Requested CUDA device, but torch.cuda is unavailable.")
		torch.cuda.set_device(device_index)
		return torch.device(f"cuda:{device_index}")
	if name == "cpu":
		return torch.device("cpu")
	if hasattr(torch, "npu") and torch.npu.is_available():
		torch.npu.set_device(device_index)
		return torch.device(f"npu:{device_index}")
	if torch.cuda.is_available():
		torch.cuda.set_device(device_index)
		return torch.device(f"cuda:{device_index}")
	return torch.device("cpu")


def synchronize_device(device: torch.device) -> None:
	if device.type == "cuda":
		torch.cuda.synchronize(device)
	elif device.type == "npu" and hasattr(torch, "npu"):
		torch.npu.synchronize()


def empty_device_cache(device: torch.device) -> None:
	if device.type == "cuda":
		torch.cuda.empty_cache()
	elif device.type == "npu" and hasattr(torch, "npu"):
		torch.npu.empty_cache()


def reset_peak_memory(device: torch.device) -> None:
	if device.type == "cuda":
		torch.cuda.reset_peak_memory_stats(device)
	elif device.type == "npu" and hasattr(torch, "npu"):
		reset = getattr(torch.npu, "reset_peak_memory_stats", None)
		if callable(reset):
			reset()


def get_memory_snapshot(device: torch.device) -> Dict[str, Optional[float]]:
	if device.type == "cuda":
		return {
			"memory_allocated_mb": torch.cuda.memory_allocated(device) / 1024 / 1024,
			"memory_reserved_mb": torch.cuda.memory_reserved(device) / 1024 / 1024,
			"max_memory_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024 / 1024,
			"max_memory_reserved_mb": torch.cuda.max_memory_reserved(device) / 1024 / 1024,
		}
	if device.type == "npu" and hasattr(torch, "npu"):
		memory_allocated = getattr(torch.npu, "memory_allocated", None)
		memory_reserved = getattr(torch.npu, "memory_reserved", None)
		max_memory_allocated = getattr(torch.npu, "max_memory_allocated", None)
		max_memory_reserved = getattr(torch.npu, "max_memory_reserved", None)
		return {
			"memory_allocated_mb": float(memory_allocated() / 1024 / 1024) if callable(memory_allocated) else None,
			"memory_reserved_mb": float(memory_reserved() / 1024 / 1024) if callable(memory_reserved) else None,
			"max_memory_allocated_mb": float(max_memory_allocated() / 1024 / 1024) if callable(max_memory_allocated) else None,
			"max_memory_reserved_mb": float(max_memory_reserved() / 1024 / 1024) if callable(max_memory_reserved) else None,
		}
	return {
		"memory_allocated_mb": None,
		"memory_reserved_mb": None,
		"max_memory_allocated_mb": None,
		"max_memory_reserved_mb": None,
	}


def subtract_optional_mb(current: Optional[float], baseline: Optional[float]) -> Optional[float]:
	if current is None or baseline is None:
		return None
	return current - baseline


def build_memory_report(device: torch.device, baseline_snapshot: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
	post_snapshot = get_memory_snapshot(device)
	baseline_allocated_mb = baseline_snapshot.get("memory_allocated_mb")
	baseline_reserved_mb = baseline_snapshot.get("memory_reserved_mb")
	post_allocated_mb = post_snapshot.get("memory_allocated_mb")
	post_reserved_mb = post_snapshot.get("memory_reserved_mb")
	peak_allocated_mb = post_snapshot.get("max_memory_allocated_mb")
	peak_reserved_mb = post_snapshot.get("max_memory_reserved_mb")
	return {
		"baseline_memory_allocated_mb": baseline_allocated_mb,
		"baseline_memory_reserved_mb": baseline_reserved_mb,
		"post_memory_allocated_mb": post_allocated_mb,
		"post_memory_reserved_mb": post_reserved_mb,
		"peak_memory_allocated_mb": peak_allocated_mb,
		"peak_memory_reserved_mb": peak_reserved_mb,
		"inference_memory_allocated_delta_mb": subtract_optional_mb(post_allocated_mb, baseline_allocated_mb),
		"inference_memory_reserved_delta_mb": subtract_optional_mb(post_reserved_mb, baseline_reserved_mb),
		"inference_peak_memory_allocated_delta_mb": subtract_optional_mb(peak_allocated_mb, baseline_allocated_mb),
		"inference_peak_memory_reserved_delta_mb": subtract_optional_mb(peak_reserved_mb, baseline_reserved_mb),
	}


def resolve_dataset_path(raw_path: str) -> Path:
	if raw_path:
		path = Path(raw_path).expanduser().resolve()
		if not path.is_file():
			raise FileNotFoundError(f"Dataset path does not exist: {path}")
		return path
	if DEFAULT_REQUESTED_DATASET.is_file():
		return DEFAULT_REQUESTED_DATASET
	if DEFAULT_FALLBACK_DATASET.is_file():
		return DEFAULT_FALLBACK_DATASET
	raise FileNotFoundError(
		f"Neither requested dataset {DEFAULT_REQUESTED_DATASET} nor fallback dataset {DEFAULT_FALLBACK_DATASET} exists."
	)


def load_record(dataset_path: Path, sample_index: int) -> Dict[str, Any]:
	if sample_index < 0:
		raise ValueError("sample_index must be >= 0")
	for index, record in enumerate(iter_records(dataset_path)):
		if index == sample_index:
			return record
	raise IndexError(f"sample_index={sample_index} is out of range for dataset {dataset_path}")


def load_records(dataset_path: Path, sample_index: int, n_samples: int) -> List[tuple[int, Dict[str, Any]]]:
	if sample_index < 0:
		raise ValueError("sample_index must be >= 0")
	if n_samples <= 0:
		raise ValueError("n_samples must be > 0")
	stop_index = sample_index + n_samples
	selected_records: List[tuple[int, Dict[str, Any]]] = []
	for index, record in enumerate(iter_records(dataset_path)):
		if index < sample_index:
			continue
		if index >= stop_index:
			break
		selected_records.append((index, record))
	if len(selected_records) < n_samples:
		raise IndexError(
			f"Requested {n_samples} samples starting at sample_index={sample_index}, "
			f"but only found {len(selected_records)} in {dataset_path}."
		)
	return selected_records


def convert_swift_messages_to_conversations(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	conversations: List[Dict[str, Any]] = []
	role_mapping = {
		"system": "system",
		"user": "human",
		"assistant": "gpt",
	}
	for message in messages:
		role = str(message.get("role", "")).strip().lower()
		if role not in role_mapping:
			raise ValueError(f"Unsupported swift message role: {role!r}")
		conversations.append(
			{
				"from": role_mapping[role],
				"value": str(message.get("content", "")),
			}
		)
	return conversations


def convert_swift_record_to_generation_sample(record: Dict[str, Any]) -> Dict[str, Any]:
	messages = record.get("messages")
	if not isinstance(messages, list) or not messages:
		raise ValueError("Swift-format record is missing a non-empty 'messages' list.")
	sample: Dict[str, Any] = {
		"id": record.get("id"),
		"conversations": convert_swift_messages_to_conversations(messages),
	}
	images = record.get("images")
	if isinstance(images, list) and images:
		sample["image"] = list(images)
	videos = record.get("videos")
	if isinstance(videos, list) and videos:
		sample["video"] = list(videos)
	if record.get("data_path"):
		sample["data_path"] = str(record["data_path"])
	return sample


def normalize_record_for_inference(record: Dict[str, Any], dataset_path: Path) -> Dict[str, Any]:
	normalized = json.loads(json.dumps(record, ensure_ascii=False))
	if normalized.get("messages") and not normalized.get("conversations"):
		normalized = convert_swift_record_to_generation_sample(normalized)
	normalize_image_field(normalized)
	if not normalized.get("data_path"):
		normalized["data_path"] = str(dataset_path.parent)
	return normalized


def decode_generation(processor: AutoProcessor, inputs: Dict[str, Any], generated_ids: torch.Tensor) -> Dict[str, Any]:
	prompt_len = inputs["input_ids"].shape[-1]
	generated_token_count = int(generated_ids.shape[-1] - prompt_len)
	generated_suffix = processor.tokenizer.decode(
		generated_ids[0, prompt_len:],
		skip_special_tokens=True,
	).strip()
	generated_answer = vqa_swift.format_generation_text_for_metrics(generated_suffix, None)
	return {
		"prompt_token_count": int(prompt_len),
		"generated_token_count": generated_token_count,
		"output_token_count": int(generated_ids.shape[-1]),
		"generated_text": generated_answer,
	}


def format_points_for_json(points: List[tuple[float, float]]) -> List[List[float]]:
	return [[float(x_value), float(y_value)] for x_value, y_value in points]


def build_trajectory_metrics(
	generated_answer: str,
	reference_answer: str,
	expected_waypoint_count: int,
) -> Dict[str, Any]:
	raw_prediction_points = vqa_swift.extract_relaxed_trajectory_points(generated_answer)
	raw_reference_points = vqa_swift.extract_relaxed_trajectory_points(reference_answer)
	prediction_points = vqa_swift.normalize_trajectory_points(raw_prediction_points, expected_waypoint_count)
	reference_points = vqa_swift.normalize_trajectory_points(raw_reference_points, expected_waypoint_count)
	prediction_is_valid = len(prediction_points) == expected_waypoint_count
	reference_is_valid = len(reference_points) == expected_waypoint_count
	ade = (
		vqa_swift.average_displacement_error(prediction_points, reference_points)
		if prediction_is_valid and reference_is_valid
		else None
	)
	fde = (
		vqa_swift.final_displacement_error(prediction_points, reference_points)
		if prediction_is_valid and reference_is_valid
		else None
	)
	summary = vqa_swift.summarize_trajectory_metrics(
		[
			{
				"generated_answer": generated_answer,
				"reference_answer": reference_answer,
			}
		],
		expected_waypoint_count,
	)
	return {
		"expected_waypoint_count": expected_waypoint_count,
		"prediction_waypoint_count": len(raw_prediction_points),
		"reference_waypoint_count": len(raw_reference_points),
		"prediction_format_valid": prediction_is_valid,
		"reference_format_valid": reference_is_valid,
		"scored": prediction_is_valid and reference_is_valid,
		"ade": float(ade) if ade is not None else None,
		"fde": float(fde) if fde is not None else None,
		"prediction_points": format_points_for_json(prediction_points),
		"reference_points": format_points_for_json(reference_points),
		"summary": summary,
	}


def get_image_feature_stats(model) -> Dict[str, Any]:
	base_model = getattr(model, "model", model)
	stats = getattr(base_model, "_last_image_feature_stats", None)
	if isinstance(stats, dict):
		return stats
	return {}


def reset_forward_timing_stats(model) -> None:
	base_model = getattr(model, "model", model)
	setattr(base_model, "_last_forward_timing_stats", {})


def get_forward_timing_stats(model) -> Dict[str, Any]:
	base_model = getattr(model, "model", model)
	stats = getattr(base_model, "_last_forward_timing_stats", None)
	if isinstance(stats, dict):
		return {key: value for key, value in stats.items()}
	return {}


def get_quantization_stats(model) -> Dict[str, Any]:
	stats = getattr(model, "_runtime_quantization_stats", None)
	if isinstance(stats, dict):
		return {key: value for key, value in stats.items() if key not in {"records", "skipped"}}
	return {}


def get_prompt_compression_stats(prompt_token_count: int, image_feature_stats: Dict[str, Any]) -> Dict[str, Any]:
	original_image_token_count = image_feature_stats.get("image_token_count_before_compression")
	compressed_image_token_count = image_feature_stats.get("image_token_count")
	if not isinstance(original_image_token_count, int) or not isinstance(compressed_image_token_count, int):
		return {"inference_prompt_token_count": prompt_token_count}
	prompt_token_reduction = original_image_token_count - compressed_image_token_count
	compressed_prompt_token_count = prompt_token_count - prompt_token_reduction
	return {
		"inference_prompt_token_count": compressed_prompt_token_count,
		"compressed_prompt_token_count": compressed_prompt_token_count,
		"prompt_token_reduction": prompt_token_reduction,
		"prompt_token_reduction_ratio": (
			0.0 if prompt_token_count == 0 else prompt_token_reduction / prompt_token_count
		),
	}


def load_model_and_processor(args: argparse.Namespace, device: torch.device):
	vqa_swift.apply_runtime_patches()
	processor = AutoProcessor.from_pretrained(
		args.model_path,
		padding_side="right",
		use_fast=False,
	)
	model = AutoModelForImageTextToText.from_pretrained(
		args.model_path,
		dtype=resolve_dtype(args.dtype),
		attn_implementation=args.attn_implementation,
		low_cpu_mem_usage=True,
	)
	if args.quantization == "w8a16-weight-only":
		from npu_weight_only_quant import quantize_model_weight_only_int8

		quantization_stats = quantize_model_weight_only_int8(model, scale_dtype=resolve_dtype(args.dtype))
		setattr(model, "_runtime_quantization_stats", quantization_stats)
	model.to(device)
	model.eval()
	base_model = getattr(model, "model", model)
	requested_image_token_k = 0 if args.disable_image_token_compression else max(int(args.image_token_k), 0)
	setattr(base_model, "_image_token_kmeans_clusters", requested_image_token_k)
	return model, processor


def run_loaded_model_sample(
	args: argparse.Namespace,
	device: torch.device,
	dataset_path: Path,
	sample_index: int,
	record: Dict[str, Any],
	model,
	processor: AutoProcessor,
) -> Dict[str, Any]:
	sample_start_time = time.perf_counter()
	normalized = normalize_record_for_inference(record, dataset_path)
	source, human_prompt, reference_answer = vqa_swift.prepare_generation_source(normalized)
	inputs = vqa_swift.prepare_generation_inputs(processor, source, device)
	synchronize_device(device)
	preprocess_elapsed_seconds = time.perf_counter() - sample_start_time
	baseline_memory_snapshot = get_memory_snapshot(device)
	reset_peak_memory(device)
	synchronize_device(device)
	reset_forward_timing_stats(model)
	generate_start_time = time.perf_counter()
	with torch.inference_mode():
		generated_ids = model.generate(
			**inputs,
			max_new_tokens=args.max_new_tokens,
			do_sample=False,
			synced_gpus=False,
		)
	synchronize_device(device)
	generate_elapsed_seconds = time.perf_counter() - generate_start_time
	postprocess_start_time = time.perf_counter()
	decode_stats = decode_generation(processor, inputs, generated_ids)
	trajectory_metrics = build_trajectory_metrics(
		generated_answer=str(decode_stats["generated_text"]),
		reference_answer=str(reference_answer),
		expected_waypoint_count=args.waypoint_count,
	)
	image_feature_stats = get_image_feature_stats(model)
	forward_timing_stats = get_forward_timing_stats(model)
	memory_report = build_memory_report(device, baseline_memory_snapshot)
	postprocess_elapsed_seconds = time.perf_counter() - postprocess_start_time
	sample_wall_seconds = time.perf_counter() - sample_start_time
	result = {
		"dataset_path": str(dataset_path),
		"requested_dataset_path": str(DEFAULT_REQUESTED_DATASET),
		"sample_index": sample_index,
		"id": record.get("id", sample_index),
		"model_path": args.model_path,
		"device": str(device),
		"dtype": args.dtype,
		"quantization": args.quantization,
		"image_token_k": 0 if args.disable_image_token_compression else max(int(args.image_token_k), 0),
		"image_token_compression_enabled": not args.disable_image_token_compression and int(args.image_token_k) > 0,
		"attn_implementation": args.attn_implementation,
		"human_prompt": human_prompt,
		"reference_answer": reference_answer,
		**decode_stats,
		"generated_answer": decode_stats["generated_text"],
		"trajectory_metrics": trajectory_metrics,
		"ade": trajectory_metrics["ade"],
		"fde": trajectory_metrics["fde"],
		**get_prompt_compression_stats(int(decode_stats["prompt_token_count"]), image_feature_stats),
		"image_feature_stats": image_feature_stats,
		"model_forward_timing": forward_timing_stats,
		"preprocess_elapsed_seconds": round(preprocess_elapsed_seconds, 6),
		"generate_elapsed_seconds": round(generate_elapsed_seconds, 6),
		"postprocess_elapsed_seconds": round(postprocess_elapsed_seconds, 6),
		"sample_wall_seconds": round(sample_wall_seconds, 6),
		"elapsed_seconds": round(generate_elapsed_seconds, 6),
		"elapsed_seconds_definition": "model.generate wall time with device synchronization; excludes preprocessing and postprocessing",
		"memory": memory_report,
	}
	del inputs, generated_ids
	empty_device_cache(device)
	return result


def average_numeric(values: List[Any]) -> Optional[float]:
	numeric_values = [float(value) for value in values if isinstance(value, (int, float))]
	if not numeric_values:
		return None
	return sum(numeric_values) / len(numeric_values)


def average_nested_numeric(sample_results: List[Dict[str, Any]], *keys: str) -> Optional[float]:
	values: List[Any] = []
	for result in sample_results:
		current: Any = result
		for key in keys:
			if not isinstance(current, dict):
				current = None
				break
			current = current.get(key)
		values.append(current)
	return average_numeric(values)


def build_multi_sample_summary(sample_results: List[Dict[str, Any]], expected_waypoint_count: int) -> Dict[str, Any]:
	generation_rows = [
		{
			"generated_answer": result.get("generated_answer", ""),
			"reference_answer": result.get("reference_answer", ""),
		}
		for result in sample_results
	]
	trajectory_summary = vqa_swift.summarize_trajectory_metrics(generation_rows, expected_waypoint_count)
	elapsed_values = [result.get("elapsed_seconds") for result in sample_results]
	generate_elapsed_values = [result.get("generate_elapsed_seconds") for result in sample_results]
	preprocess_elapsed_values = [result.get("preprocess_elapsed_seconds") for result in sample_results]
	postprocess_elapsed_values = [result.get("postprocess_elapsed_seconds") for result in sample_results]
	sample_wall_values = [result.get("sample_wall_seconds") for result in sample_results]
	total_elapsed_seconds = sum(float(value) for value in elapsed_values if isinstance(value, (int, float)))
	total_sample_wall_seconds = sum(float(value) for value in sample_wall_values if isinstance(value, (int, float)))
	summary = {
		**trajectory_summary,
		"evaluated_sample_count": len(sample_results),
		"total_elapsed_seconds": round(total_elapsed_seconds, 6),
		"avg_elapsed_seconds": average_numeric(elapsed_values),
		"elapsed_seconds_definition": "model.generate wall time with device synchronization; excludes preprocessing and postprocessing",
		"total_generate_elapsed_seconds": round(total_elapsed_seconds, 6),
		"avg_generate_elapsed_seconds": average_numeric(generate_elapsed_values),
		"total_sample_wall_seconds": round(total_sample_wall_seconds, 6),
		"avg_sample_wall_seconds": average_numeric(sample_wall_values),
		"avg_preprocess_elapsed_seconds": average_numeric(preprocess_elapsed_values),
		"avg_postprocess_elapsed_seconds": average_numeric(postprocess_elapsed_values),
		"avg_prompt_token_count": average_nested_numeric(sample_results, "prompt_token_count"),
		"avg_inference_prompt_token_count": average_nested_numeric(sample_results, "inference_prompt_token_count"),
		"avg_generated_token_count": average_nested_numeric(sample_results, "generated_token_count"),
		"avg_image_token_count_before_compression": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"image_token_count_before_compression",
		),
		"avg_image_token_count": average_nested_numeric(sample_results, "image_feature_stats", "image_token_count"),
		"avg_image_token_reduction": average_nested_numeric(sample_results, "image_feature_stats", "image_token_reduction"),
		"avg_image_token_reduction_ratio": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"image_token_reduction_ratio",
		),
		"avg_kmeans_elapsed_seconds": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"kmeans_elapsed_seconds",
		),
		"avg_visual_encoder_elapsed_seconds": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"visual_encoder_elapsed_seconds",
		),
		"avg_image_feature_total_elapsed_seconds": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"image_feature_total_elapsed_seconds",
		),
		"avg_sequence_compression_elapsed_seconds": average_nested_numeric(
			sample_results,
			"image_feature_stats",
			"sequence_compression_elapsed_seconds",
		),
		"avg_language_model_prefill_elapsed_seconds": average_nested_numeric(
			sample_results,
			"model_forward_timing",
			"language_model_prefill_elapsed_seconds",
		),
		"avg_language_model_decode_elapsed_seconds": average_nested_numeric(
			sample_results,
			"model_forward_timing",
			"language_model_decode_elapsed_seconds",
		),
		"avg_language_model_total_elapsed_seconds": average_nested_numeric(
			sample_results,
			"model_forward_timing",
			"language_model_total_elapsed_seconds",
		),
		"avg_language_model_prefill_sequence_length": average_nested_numeric(
			sample_results,
			"model_forward_timing",
			"language_model_prefill_sequence_length",
		),
		"avg_peak_memory_allocated_delta_mb": average_nested_numeric(
			sample_results,
			"memory",
			"inference_peak_memory_allocated_delta_mb",
		),
		"avg_peak_memory_reserved_delta_mb": average_nested_numeric(
			sample_results,
			"memory",
			"inference_peak_memory_reserved_delta_mb",
		),
	}
	return summary


def run_samples_once(args: argparse.Namespace, device: torch.device) -> Dict[str, Any]:
	total_start_time = time.perf_counter()
	dataset_load_start_time = time.perf_counter()
	dataset_path = resolve_dataset_path(args.dataset_path)
	selected_records = load_records(dataset_path, args.sample_index, args.n_samples)
	dataset_load_seconds = time.perf_counter() - dataset_load_start_time
	load_start_time = time.perf_counter()
	model, processor = load_model_and_processor(args, device)
	model_load_seconds = time.perf_counter() - load_start_time
	sample_results: List[Dict[str, Any]] = []
	run_start_time = time.perf_counter()
	try:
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
		summary = build_multi_sample_summary(sample_results, args.waypoint_count)
		evaluation_wall_seconds = time.perf_counter() - run_start_time
		total_wall_seconds = time.perf_counter() - total_start_time
		return {
			"dataset_path": str(dataset_path),
			"requested_dataset_path": str(DEFAULT_REQUESTED_DATASET),
			"sample_index_start": args.sample_index,
			"n_samples_requested": args.n_samples,
			"n_samples_evaluated": len(sample_results),
			"model_path": args.model_path,
			"device": str(device),
			"dtype": args.dtype,
			"quantization": args.quantization,
			"quantization_stats": get_quantization_stats(model),
			"image_token_k": 0 if args.disable_image_token_compression else max(int(args.image_token_k), 0),
			"image_token_compression_enabled": not args.disable_image_token_compression and int(args.image_token_k) > 0,
			"attn_implementation": args.attn_implementation,
			"max_new_tokens": args.max_new_tokens,
			"waypoint_count": args.waypoint_count,
			"dataset_load_seconds": round(dataset_load_seconds, 6),
			"model_load_seconds": round(model_load_seconds, 6),
			"evaluation_wall_seconds": round(evaluation_wall_seconds, 6),
			"total_wall_seconds": round(total_wall_seconds, 6),
			"total_wall_seconds_definition": "dataset selection plus model load plus evaluation loop wall time; excludes process startup and JSON file writing",
			"summary": summary,
			"ade": summary.get("trajectory_ade"),
			"fde": summary.get("trajectory_fde"),
			"samples": sample_results,
		}
	finally:
		del model
		empty_device_cache(device)


def should_retry_on_cpu(args: argparse.Namespace, device: torch.device, error: RuntimeError) -> bool:
	if args.device != "auto":
		return False
	if device.type == "cpu":
		return False
	message = str(error).lower()
	return "out of memory" in message or "oom" in message


def run_single_sample(args: argparse.Namespace) -> Dict[str, Any]:
	device = resolve_device(args.device, args.device_index)
	try:
		return run_samples_once(args, device)
	except RuntimeError as error:
		if not should_retry_on_cpu(args, device, error):
			raise
		fallback_device = torch.device("cpu")
		print(f"=== accelerator inference failed on {device}; retrying on {fallback_device}: {error} ===")
		result = run_samples_once(args, fallback_device)
		result["requested_device"] = args.device
		result["fallback_from_device"] = str(device)
		return result


def main() -> None:
	args = parse_args()
	result = run_single_sample(args)
	output_path = Path(args.output_path).expanduser()
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as handle:
		json.dump(result, handle, ensure_ascii=False, indent=2)
		handle.write("\n")
	print(json.dumps(result, ensure_ascii=False, indent=2))
	print(f"=== result written: {output_path} ===")


if __name__ == "__main__":
	main()
