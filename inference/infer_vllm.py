import argparse
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from infer_fast import (
	DEFAULT_REQUESTED_DATASET,
	build_memory_report,
	build_multi_sample_summary,
	build_trajectory_metrics,
	get_memory_snapshot,
	load_records,
	normalize_record_for_inference,
	reset_peak_memory,
	resolve_dataset_path,
	resolve_device,
	synchronize_device,
)


WORK_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[1]
for candidate in (WORK_ROOT, REPO_ROOT):
	if str(candidate) not in sys.path:
		sys.path.insert(0, str(candidate))


from qwen_VQA import vqa_swift


DEFAULT_MODEL_PATH = Path("/cache/output/qwen_coc_new_run/checkpoint-550")
DEFAULT_OUTPUT_PATH = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/vllm_single_sample_result.json")
VLLM_IMAGE_PRUNING_ENV = "QWEN_VQA_ENABLE_VLLM_IMAGE_TOKEN_PRUNING"
VLLM_IMAGE_TOKEN_K_ENV = "QWEN_VQA_VLLM_IMAGE_TOKEN_K"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Run Qwen2.5-VL inference through vLLM and report ADE/FDE.")
	parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local Qwen2.5-VL checkpoint path.")
	parser.add_argument("--dataset-path", default="", help="Dataset path. Empty uses infer_fast.py defaults.")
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
	parser.add_argument("--waypoint-count", type=int, default=8, help="Expected trajectory waypoint count.")
	parser.add_argument(
		"--image-token-k",
		type=int,
		default=0,
		help="Number of image tokens to keep inside vLLM after k-means compression. Use 0 to disable compression.",
	)
	parser.add_argument(
		"--disable-image-token-compression",
		action="store_true",
		help="Disable vLLM-side image token compression even when --image-token-k is set.",
	)
	parser.add_argument(
		"--precompute-image-embeds",
		action="store_true",
		help="Precompute compressed image embeddings outside vLLM and pass selected token indices for correct mRoPE reconstruction.",
	)
	parser.add_argument(
		"--precompute-device",
		default="cpu",
		choices=["auto", "npu", "cuda", "cpu"],
		help="Device used for external image embedding precompute when --precompute-image-embeds is enabled.",
	)
	parser.add_argument(
		"--precompute-device-index",
		type=int,
		default=0,
		help="Accelerator index for external image embedding precompute.",
	)
	parser.add_argument(
		"--dtype",
		default="bfloat16",
		choices=["auto", "bfloat16", "float16", "float32"],
		help="vLLM model dtype.",
	)
	parser.add_argument(
		"--device",
		default="npu",
		choices=["auto", "npu", "cuda", "cpu"],
		help="vLLM execution device. For Ascend tests, keep npu.",
	)
	parser.add_argument("--tensor-parallel-size", type=int, default=1, help="vLLM tensor parallel size.")
	parser.add_argument("--max-model-len", type=int, default=0, help="Optional vLLM max_model_len override.")
	parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="vLLM memory utilization.")
	parser.add_argument("--max-images-per-prompt", type=int, default=8, help="vLLM multimodal image limit.")
	parser.add_argument("--enforce-eager", action="store_true", help="Pass enforce_eager=True to vLLM.")
	parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH), help="JSON output path.")
	return parser.parse_args()


def package_version(name: str) -> Optional[str]:
	try:
		return importlib.metadata.version(name)
	except importlib.metadata.PackageNotFoundError:
		return None


def write_result(result: Dict[str, Any], output_path: Path) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as handle:
		json.dump(result, handle, ensure_ascii=False, indent=2)
		handle.write("\n")
	print(json.dumps(result, ensure_ascii=False, indent=2))
	print(f"=== result written: {output_path} ===")


def build_skipped_result(args: argparse.Namespace, missing_packages: List[str], reason: str) -> Dict[str, Any]:
	return {
		"status": "skipped",
		"engine": "vllm",
		"reason": reason,
		"missing_packages": missing_packages,
		"model_path": args.model_path,
		"dataset_path": args.dataset_path or str(DEFAULT_REQUESTED_DATASET),
		"sample_index_start": args.sample_index,
		"n_samples_requested": args.n_samples,
		"device": args.device,
		"dtype": args.dtype,
		"image_token_k": get_requested_image_token_k(args),
		"image_token_compression_enabled": get_requested_image_token_k(args) > 0,
		"vllm_version": package_version("vllm"),
		"vllm_ascend_version": package_version("vllm-ascend"),
		"note": "Install a vLLM build plus vllm-ascend matching the local CANN/torch_npu stack before running Ascend NPU vLLM tests.",
	}


def check_vllm_ready(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
	missing_packages = []
	if importlib.util.find_spec("vllm") is None:
		missing_packages.append("vllm")
	if args.device == "npu" and importlib.util.find_spec("vllm_ascend") is None:
		missing_packages.append("vllm_ascend")
	if missing_packages:
		return build_skipped_result(args, missing_packages, "missing_dependency")
	return None


def get_requested_image_token_k(args: argparse.Namespace) -> int:
	if args.disable_image_token_compression:
		return 0
	try:
		return max(int(args.image_token_k), 0)
	except (TypeError, ValueError):
		return 0


def should_use_precomputed_image_embeds(args: argparse.Namespace) -> bool:
	return get_requested_image_token_k(args) > 0 and bool(args.precompute_image_embeds)


def prepend_pythonpath(path: Path) -> None:
	path_str = str(path)
	current = os.environ.get("PYTHONPATH", "")
	parts = [item for item in current.split(os.pathsep) if item]
	if path_str in parts:
		return
	os.environ["PYTHONPATH"] = path_str if not current else f"{path_str}{os.pathsep}{current}"


def prepare_vllm_runtime(args: argparse.Namespace) -> None:
	prepend_pythonpath(Path(__file__).resolve().parent)
	requested_image_token_k = get_requested_image_token_k(args)
	if requested_image_token_k > 0:
		os.environ[VLLM_IMAGE_PRUNING_ENV] = "1"
		os.environ[VLLM_IMAGE_TOKEN_K_ENV] = str(requested_image_token_k)
		from vllm_qwen2_5_vl_patch import apply_patch

		apply_patch()
	else:
		os.environ.pop(VLLM_IMAGE_PRUNING_ENV, None)
		os.environ.pop(VLLM_IMAGE_TOKEN_K_ENV, None)


def load_image_for_vllm(image_value: Any) -> Image.Image:
	if isinstance(image_value, Image.Image):
		return image_value.convert("RGB")
	if not isinstance(image_value, str):
		raise TypeError(f"Unsupported image value for vLLM: {type(image_value)!r}")
	if image_value.startswith("obs://"):
		return vqa_swift.load_obs_image(image_value)
	image = Image.open(image_value)
	image = ImageOps.exif_transpose(image)
	return image.convert("RGB")


def extract_images_from_messages(messages: List[Dict[str, Any]]) -> List[Image.Image]:
	images: List[Image.Image] = []
	for message in messages:
		content = message.get("content", [])
		if not isinstance(content, list):
			continue
		for element in content:
			if not isinstance(element, dict):
				continue
			if element.get("type") == "image":
				images.append(load_image_for_vllm(element.get("image")))
			elif element.get("type") == "video":
				raise ValueError("vLLM test script currently supports image prompts only, not video prompts.")
	return images


def resolve_precompute_dtype(name: str) -> torch.dtype:
	if name == "float32":
		return torch.float32
	if name == "float16":
		return torch.float16
	return torch.bfloat16


def load_pruning_precompute_model(args: argparse.Namespace):
	device = resolve_device(args.precompute_device, args.precompute_device_index)
	model = AutoModelForImageTextToText.from_pretrained(
		args.model_path,
		dtype=resolve_precompute_dtype(args.dtype),
		attn_implementation="sdpa",
		low_cpu_mem_usage=True,
	)
	model.to(device)
	model.eval()
	base_model = getattr(model, "model", model)
	setattr(base_model, "_image_token_kmeans_clusters", get_requested_image_token_k(args))
	return {"model": model, "device": device}


def pad_selected_token_indices(selected_token_indices: List[torch.Tensor]) -> torch.Tensor:
	if not selected_token_indices:
		return torch.empty((0, 0), dtype=torch.long)
	max_length = max(int(indices.numel()) for indices in selected_token_indices)
	if max_length <= 0:
		return torch.empty((len(selected_token_indices), 0), dtype=torch.long)
	padded = torch.full((len(selected_token_indices), max_length), -1, dtype=torch.long)
	for row_index, indices in enumerate(selected_token_indices):
		length = int(indices.numel())
		if length > 0:
			padded[row_index, :length] = indices.detach().to("cpu", dtype=torch.long)
	return padded


def build_vllm_request(
	processor: AutoProcessor,
	record: Dict[str, Any],
	dataset_path: Path,
	pruning_precompute: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
	normalized = normalize_record_for_inference(record, dataset_path)
	source, human_prompt, reference_answer = vqa_swift.prepare_generation_source(normalized)
	messages = vqa_swift.build_messages(source, source.get("data_path", ""))
	messages = vqa_swift.materialize_generation_messages(messages)
	try:
		prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, video_fps=2)
	except TypeError:
		prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
	images = extract_images_from_messages(messages)
	request: Dict[str, Any] = {"prompt": prompt}
	precomputed_image_token_count = None
	if images:
		if pruning_precompute is None:
			request["multi_modal_data"] = {"image": images[0] if len(images) == 1 else images}
		else:
			inputs = vqa_swift.prepare_generation_inputs(processor, source, pruning_precompute["device"])
			base_model = getattr(pruning_precompute["model"], "model", pruning_precompute["model"])
			with torch.inference_mode():
				image_embeds = base_model.get_image_features(
					pixel_values=inputs["pixel_values"],
					image_grid_thw=inputs.get("image_grid_thw"),
				)
			selection = getattr(base_model, "_last_image_feature_selection", {})
			selected_token_indices = selection.get("selected_token_indices") or []
			image_grid_thw = inputs.get("image_grid_thw")
			if image_grid_thw is None:
				raise ValueError("image_grid_thw is required for external image embedding precompute.")
			flat_image_embeds = (
				torch.cat([embed.detach().to("cpu") for embed in image_embeds], dim=0)
				if image_embeds
				else torch.empty((0, 0), dtype=torch.bfloat16)
			)
			precomputed_image_token_count = int(sum(int(embed.shape[0]) for embed in image_embeds))
			request["multi_modal_data"] = {
				"image": {
					"image_embeds": flat_image_embeds,
					"image_grid_thw": image_grid_thw.detach().to("cpu"),
					"image_selected_token_indices": pad_selected_token_indices(selected_token_indices),
				}
			}
	return {
		"request": request,
		"prompt": prompt,
		"human_prompt": human_prompt,
		"reference_answer": reference_answer,
		"image_count": len(images),
		"precomputed_image_token_count": precomputed_image_token_count,
	}


def count_prompt_tokens(processor: AutoProcessor, prompt: str) -> int:
	tokenizer = processor.tokenizer
	return len(tokenizer.encode(prompt, add_special_tokens=False))


def load_vllm_engine(args: argparse.Namespace):
	prepare_vllm_runtime(args)
	from vllm import LLM

	engine_kwargs: Dict[str, Any] = {
		"model": args.model_path,
		"trust_remote_code": True,
		"dtype": args.dtype,
		"tensor_parallel_size": args.tensor_parallel_size,
		"gpu_memory_utilization": args.gpu_memory_utilization,
		"limit_mm_per_prompt": {"image": args.max_images_per_prompt},
	}
	if args.max_model_len > 0:
		engine_kwargs["max_model_len"] = args.max_model_len
	if args.enforce_eager:
		engine_kwargs["enforce_eager"] = True
	return LLM(**engine_kwargs)


def run_loaded_vllm_sample(
	args: argparse.Namespace,
	device,
	dataset_path: Path,
	sample_index: int,
	record: Dict[str, Any],
	llm,
	processor: AutoProcessor,
	sampling_params,
	pruning_precompute: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
	sample_start_time = time.perf_counter()
	preprocess_start_time = time.perf_counter()
	prepared = build_vllm_request(processor, record, dataset_path, pruning_precompute=pruning_precompute)
	preprocess_elapsed_seconds = time.perf_counter() - preprocess_start_time
	synchronize_device(device)
	baseline_memory_snapshot = get_memory_snapshot(device)
	reset_peak_memory(device)
	generate_start_time = time.perf_counter()
	outputs = llm.generate([prepared["request"]], sampling_params)
	synchronize_device(device)
	generate_elapsed_seconds = time.perf_counter() - generate_start_time
	postprocess_start_time = time.perf_counter()
	request_output = outputs[0]
	generation = request_output.outputs[0]
	generated_text = vqa_swift.format_generation_text_for_metrics(generation.text, None)
	prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
	if prompt_token_ids is not None:
		prompt_token_count = len(prompt_token_ids)
	else:
		prompt_token_count = count_prompt_tokens(processor, prepared["prompt"])
	generated_token_ids = getattr(generation, "token_ids", None) or []
	trajectory_metrics = build_trajectory_metrics(
		generated_answer=generated_text,
		reference_answer=str(prepared["reference_answer"]),
		expected_waypoint_count=args.waypoint_count,
	)
	memory_report = build_memory_report(device, baseline_memory_snapshot)
	postprocess_elapsed_seconds = time.perf_counter() - postprocess_start_time
	sample_wall_seconds = time.perf_counter() - sample_start_time
	return {
		"dataset_path": str(dataset_path),
		"requested_dataset_path": str(DEFAULT_REQUESTED_DATASET),
		"sample_index": sample_index,
		"id": record.get("id", sample_index),
		"engine": "vllm",
		"model_path": args.model_path,
		"device": args.device,
		"dtype": args.dtype,
		"image_token_k": get_requested_image_token_k(args),
		"image_token_compression_enabled": get_requested_image_token_k(args) > 0,
		"precompute_image_embeds": should_use_precomputed_image_embeds(args),
		"human_prompt": prepared["human_prompt"],
		"reference_answer": prepared["reference_answer"],
		"prompt_token_count": prompt_token_count,
		"inference_prompt_token_count": prompt_token_count,
		"generated_token_count": len(generated_token_ids),
		"generated_text": generated_text,
		"generated_answer": generated_text,
		"finish_reason": getattr(generation, "finish_reason", None),
		"stop_reason": getattr(generation, "stop_reason", None),
		"image_count": prepared["image_count"],
		"precomputed_image_token_count": prepared.get("precomputed_image_token_count"),
		"trajectory_metrics": trajectory_metrics,
		"ade": trajectory_metrics["ade"],
		"fde": trajectory_metrics["fde"],
		"preprocess_elapsed_seconds": round(preprocess_elapsed_seconds, 6),
		"generate_elapsed_seconds": round(generate_elapsed_seconds, 6),
		"postprocess_elapsed_seconds": round(postprocess_elapsed_seconds, 6),
		"sample_wall_seconds": round(sample_wall_seconds, 6),
		"elapsed_seconds": round(generate_elapsed_seconds, 6),
		"elapsed_seconds_definition": (
			"vLLM generate wall time for one request; excludes preprocessing and postprocessing. "
			"When precompute_image_embeds=true, external image encoding and k-means pruning are counted in preprocess_elapsed_seconds."
		),
		"memory": memory_report,
	}


def run_vllm(args: argparse.Namespace) -> Dict[str, Any]:
	from vllm import SamplingParams

	total_start_time = time.perf_counter()
	dataset_load_start_time = time.perf_counter()
	dataset_path = resolve_dataset_path(args.dataset_path)
	selected_records = load_records(dataset_path, args.sample_index, args.n_samples)
	dataset_load_seconds = time.perf_counter() - dataset_load_start_time
	processor_start_time = time.perf_counter()
	processor = AutoProcessor.from_pretrained(args.model_path, padding_side="right", use_fast=False)
	processor_load_seconds = time.perf_counter() - processor_start_time
	engine_start_time = time.perf_counter()
	llm = load_vllm_engine(args)
	engine_load_seconds = time.perf_counter() - engine_start_time
	device = resolve_device(args.device, 0)
	pruning_precompute = None
	precompute_model_load_seconds = 0.0
	if should_use_precomputed_image_embeds(args):
		precompute_model_start_time = time.perf_counter()
		pruning_precompute = load_pruning_precompute_model(args)
		precompute_model_load_seconds = time.perf_counter() - precompute_model_start_time
	sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
	sample_results: List[Dict[str, Any]] = []
	run_start_time = time.perf_counter()
	for selected_index, record in selected_records:
		sample_results.append(
			run_loaded_vllm_sample(
				args=args,
				device=device,
				dataset_path=dataset_path,
				sample_index=selected_index,
				record=record,
				llm=llm,
				processor=processor,
				sampling_params=sampling_params,
				pruning_precompute=pruning_precompute,
			)
		)
	summary = build_multi_sample_summary(sample_results, args.waypoint_count)
	evaluation_wall_seconds = time.perf_counter() - run_start_time
	total_wall_seconds = time.perf_counter() - total_start_time
	return {
		"status": "ok",
		"engine": "vllm",
		"vllm_version": package_version("vllm"),
		"vllm_ascend_version": package_version("vllm-ascend"),
		"dataset_path": str(dataset_path),
		"requested_dataset_path": str(DEFAULT_REQUESTED_DATASET),
		"sample_index_start": args.sample_index,
		"n_samples_requested": args.n_samples,
		"n_samples_evaluated": len(sample_results),
		"model_path": args.model_path,
		"device": args.device,
		"dtype": args.dtype,
		"image_token_k": get_requested_image_token_k(args),
		"image_token_compression_enabled": get_requested_image_token_k(args) > 0,
		"precompute_image_embeds": should_use_precomputed_image_embeds(args),
		"precompute_device": args.precompute_device if should_use_precomputed_image_embeds(args) else None,
		"precompute_device_index": args.precompute_device_index if should_use_precomputed_image_embeds(args) else None,
		"max_new_tokens": args.max_new_tokens,
		"waypoint_count": args.waypoint_count,
		"dataset_load_seconds": round(dataset_load_seconds, 6),
		"processor_load_seconds": round(processor_load_seconds, 6),
		"engine_load_seconds": round(engine_load_seconds, 6),
		"precompute_model_load_seconds": round(precompute_model_load_seconds, 6),
		"evaluation_wall_seconds": round(evaluation_wall_seconds, 6),
		"total_wall_seconds": round(total_wall_seconds, 6),
		"summary": summary,
		"ade": summary.get("trajectory_ade"),
		"fde": summary.get("trajectory_fde"),
		"samples": sample_results,
	}


def main() -> None:
	args = parse_args()
	output_path = Path(args.output_path).expanduser()
	skipped_result = check_vllm_ready(args)
	if skipped_result is not None:
		write_result(skipped_result, output_path)
		return
	result = run_vllm(args)
	write_result(result, output_path)


if __name__ == "__main__":
	main()
