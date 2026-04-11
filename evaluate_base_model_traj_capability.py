import argparse
import copy
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from qwen_VQA.navsim_data import iter_records, normalize_image_field
from qwen_VQA import vqa_swift


DEFAULT_DATASETS = [
	"/home/ma-user/work/data/navsim_1view_4s_onlytraj_668k.json",
	"/home/ma-user/work/data/dataset_navsim_traj.jsonl",
]
DEFAULT_OUTPUT_DIR = "/home/ma-user/work/qwen_VQA/output/base_model_traj_capability"
FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
PT_WRAPPER_PATTERN = re.compile(r"\[PT\b", re.IGNORECASE)
PAREN_CONTENT_PATTERN = re.compile(r"\(([^()]*)\)")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Probe whether the local Qwen2.5-VL-7B base model can follow trajectory-output formats on trajectory datasets."
	)
	parser.add_argument(
		"--model-path",
		default=vqa_swift.DEFAULT_MODEL_PATH,
		help="Local model path. Defaults to the Qwen2.5-VL-7B base model used by qwen_VQA.",
	)
	parser.add_argument(
		"--datasets",
		nargs="+",
		default=DEFAULT_DATASETS,
		help="Dataset paths to evaluate. Supports .json and .jsonl via navsim_data.iter_records.",
	)
	parser.add_argument(
		"--output-dir",
		default=DEFAULT_OUTPUT_DIR,
		help="Directory where per-dataset generations and summaries are written.",
	)
	parser.add_argument(
		"--max-samples",
		type=int,
		default=20,
		help="Maximum number of records to evaluate per dataset. Use 0 to consume the whole dataset.",
	)
	parser.add_argument(
		"--stride",
		type=int,
		default=1,
		help="Keep one sample every N raw records before applying max-samples.",
	)
	parser.add_argument(
		"--max-new-tokens",
		type=int,
		default=256,
		help="Generation budget per sample.",
	)
	parser.add_argument(
		"--device",
		default="auto",
		choices=["auto", "npu", "cuda", "cpu"],
		help="Execution device. auto prefers NPU, then CUDA, then CPU.",
	)
	parser.add_argument(
		"--dtype",
		default="bfloat16",
		choices=["bfloat16", "float32"],
		help="Model load dtype.",
	)
	parser.add_argument(
		"--attn-implementation",
		default="sdpa",
		help="Attention implementation passed to from_pretrained.",
	)
	parser.add_argument(
		"--assistant-prefix-mode",
		default="none",
		choices=["none", "dataset-native"],
		help="Optional assistant prefix for follow-up experiments. Default keeps the base model fully prompt-only.",
	)
	return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
	if name == "float32":
		return torch.float32
	return torch.bfloat16


def resolve_device(name: str) -> torch.device:
	if name == "npu":
		if not hasattr(torch, "npu") or not torch.npu.is_available():
			raise RuntimeError("Requested NPU device, but torch.npu is unavailable.")
		torch.npu.set_device(0)
		return torch.device("npu:0")
	if name == "cuda":
		if not torch.cuda.is_available():
			raise RuntimeError("Requested CUDA device, but torch.cuda is unavailable.")
		torch.cuda.set_device(0)
		return torch.device("cuda:0")
	if name == "cpu":
		return torch.device("cpu")
	if hasattr(torch, "npu") and torch.npu.is_available():
		torch.npu.set_device(0)
		return torch.device("npu:0")
	if torch.cuda.is_available():
		torch.cuda.set_device(0)
		return torch.device("cuda:0")
	return torch.device("cpu")


def empty_device_cache() -> None:
	if hasattr(torch, "npu") and torch.npu.is_available():
		torch.npu.empty_cache()
	elif torch.cuda.is_available():
		torch.cuda.empty_cache()


def get_last_human_prompt(record: Dict[str, Any]) -> str:
	return vqa_swift.get_last_human_prompt(record.get("conversations", []))


def get_reference_answer(record: Dict[str, Any]) -> str:
	return vqa_swift.get_reference_answer(record.get("conversations", []))


def infer_expected_format(record: Dict[str, Any], dataset_path: Path) -> str:
	reference = get_reference_answer(record)
	human_prompt = get_last_human_prompt(record).lower()
	path_name = dataset_path.name.lower()
	if "[pt" in reference.lower() or "heading" in human_prompt or "dataset_navsim_traj" in path_name:
		return "pt_heading"
	return "xy_pairs"


def dataset_native_prefix(expected_format: str) -> str:
	if expected_format == "pt_heading":
		return "Here is the planning trajectory [PT, "
	return "trajectory:"


def iter_sampled_records(dataset_path: Path, max_samples: int, stride: int) -> Iterator[Tuple[int, Dict[str, Any]]]:
	yielded = 0
	for raw_index, record in enumerate(iter_records(dataset_path)):
		if stride > 1 and raw_index % stride != 0:
			continue
		yield raw_index, record
		yielded += 1
		if max_samples > 0 and yielded >= max_samples:
			return


def normalize_record_for_inference(record: Dict[str, Any], dataset_path: Path) -> Dict[str, Any]:
	normalized = copy.deepcopy(record)
	normalize_image_field(normalized)
	if not normalized.get("data_path"):
		normalized["data_path"] = str(dataset_path.parent)
	return normalized


def extract_xy_points(text: str) -> List[Tuple[float, float]]:
	return vqa_swift.extract_eval_trajectory_points(text)


def extract_xy_points_relaxed(text: str) -> List[Tuple[float, float]]:
	strict_points = extract_xy_points(text)
	if strict_points:
		return strict_points
	pairs: List[Tuple[float, float]] = []
	for chunk in PAREN_CONTENT_PATTERN.findall(str(text or "")):
		numbers = FLOAT_PATTERN.findall(chunk)
		if len(numbers) < 2:
			continue
		pairs.append((float(numbers[0]), float(numbers[1])))
	return pairs


def extract_pt_heading_points(text: str) -> List[Tuple[float, float, float]]:
	if not isinstance(text, str):
		return []
	candidate = text.strip()
	match = PT_WRAPPER_PATTERN.search(candidate)
	if match is not None:
		candidate = candidate[match.start():]
	triples: List[Tuple[float, float, float]] = []
	for chunk in PAREN_CONTENT_PATTERN.findall(candidate):
		numbers = FLOAT_PATTERN.findall(chunk)
		if len(numbers) < 3:
			continue
		triples.append((float(numbers[0]), float(numbers[1]), float(numbers[2])))
	return triples


def extract_pt_heading_points_relaxed(text: str) -> List[Tuple[float, float, float]]:
	strict_points = extract_pt_heading_points(text)
	if strict_points:
		return strict_points
	triples: List[Tuple[float, float, float]] = []
	chunks = re.split(r"\[PT\b", str(text or ""), flags=re.IGNORECASE)
	for chunk in chunks[1:]:
		numbers = FLOAT_PATTERN.findall(chunk)
		if len(numbers) < 3:
			continue
		triples.append((float(numbers[0]), float(numbers[1]), float(numbers[2])))
	if triples:
		return triples
	numbers = FLOAT_PATTERN.findall(str(text or ""))
	if len(numbers) >= 3 and len(numbers) % 3 == 0:
		return [
			(float(numbers[index]), float(numbers[index + 1]), float(numbers[index + 2]))
			for index in range(0, len(numbers), 3)
		]
	return []


def build_generation_inputs(
	processor: AutoProcessor,
	sample: Dict[str, Any],
	device: torch.device,
	assistant_prefix: str,
) -> Dict[str, Any]:
	if not assistant_prefix:
		return vqa_swift.prepare_generation_inputs(processor, sample, device)

	messages = vqa_swift.build_messages(sample, sample.get("data_path", ""))
	messages = vqa_swift.materialize_generation_messages(messages)
	messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_prefix}]})
	prepared = processor.apply_chat_template(
		messages,
		tokenize=True,
		continue_final_message=True,
		return_dict=True,
		return_tensors="pt",
		video_fps=2,
	)
	keep_keys = {
		"input_ids", "attention_mask",
		"pixel_values", "image_grid_thw",
		"pixel_values_videos", "video_grid_thw",
		"second_per_grid_ts",
	}
	inputs: Dict[str, Any] = {}
	for key, value in prepared.items():
		if key not in keep_keys:
			continue
		if torch.is_tensor(value):
			inputs[key] = value.to(device)
		else:
			inputs[key] = value
	return inputs


def generate_answer(
	model,
	processor: AutoProcessor,
	device: torch.device,
	record: Dict[str, Any],
	dataset_path: Path,
	max_new_tokens: int,
	assistant_prefix: str,
) -> Dict[str, Any]:
	normalized = normalize_record_for_inference(record, dataset_path)
	source, human_prompt, reference_answer = vqa_swift.prepare_generation_source(normalized)
	inputs = build_generation_inputs(processor, source, device, assistant_prefix)
	with torch.inference_mode():
		generated_ids = model.generate(
			**inputs,
			max_new_tokens=max_new_tokens,
			do_sample=False,
			synced_gpus=False,
		)
	prompt_len = inputs["input_ids"].shape[-1]
	generated_suffix = processor.tokenizer.decode(
		generated_ids[0, prompt_len:],
		skip_special_tokens=True,
	).strip()
	generated_answer = f"{assistant_prefix}{generated_suffix}".strip() if assistant_prefix else generated_suffix
	return {
		"human_prompt": human_prompt,
		"reference_answer": reference_answer,
		"generated_answer": generated_answer,
	}


def validate_generated_answer(expected_format: str, generated_answer: str) -> Dict[str, Any]:
	if expected_format == "pt_heading":
		points = extract_pt_heading_points(generated_answer)
		relaxed_points = extract_pt_heading_points_relaxed(generated_answer)
		return {
			"parsed_point_count": len(points),
			"relaxed_point_count": len(relaxed_points),
			"format_valid": bool(PT_WRAPPER_PATTERN.search(generated_answer)) and len(points) == 8,
			"trajectory_like": len(points) > 0,
			"relaxed_trajectory_like": len(relaxed_points) > 0,
			"relaxed_eight_point": len(relaxed_points) == 8,
			"relaxed_at_least_eight_point": len(relaxed_points) >= 8,
		}
	points = extract_xy_points(generated_answer)
	relaxed_points = extract_xy_points_relaxed(generated_answer)
	return {
		"parsed_point_count": len(points),
		"relaxed_point_count": len(relaxed_points),
		"format_valid": len(points) == 8,
		"trajectory_like": len(points) > 0,
		"relaxed_trajectory_like": len(relaxed_points) > 0,
		"relaxed_eight_point": len(relaxed_points) == 8,
		"relaxed_at_least_eight_point": len(relaxed_points) >= 8,
	}


def validate_reference(expected_format: str, reference_answer: str) -> Dict[str, Any]:
	if expected_format == "pt_heading":
		points = extract_pt_heading_points(reference_answer)
		return {"reference_point_count": len(points), "reference_valid": len(points) == 8}
	points = extract_xy_points(reference_answer)
	return {"reference_point_count": len(points), "reference_valid": len(points) == 8}


def evaluate_dataset(
	model,
	processor: AutoProcessor,
	device: torch.device,
	dataset_path: Path,
	output_dir: Path,
	max_samples: int,
	stride: int,
	max_new_tokens: int,
	assistant_prefix_mode: str,
) -> Dict[str, Any]:
	dataset_path = dataset_path.resolve()
	output_dir.mkdir(parents=True, exist_ok=True)
	dataset_stem = dataset_path.stem
	rows_path = output_dir / f"{dataset_stem}.generations.jsonl"
	summary_path = output_dir / f"{dataset_stem}.summary.json"

	rows: List[Dict[str, Any]] = []
	point_count_counter: Counter[str] = Counter()
	common_output_counter: Counter[str] = Counter()
	reason_counter: Counter[str] = Counter()

	total = 0
	valid_count = 0
	trajectory_like_count = 0
	relaxed_trajectory_like_count = 0
	relaxed_eight_point_count = 0
	relaxed_at_least_eight_point_count = 0
	non_empty_count = 0
	prefix_only_count = 0
	reference_valid_count = 0
	first_expected_format: Optional[str] = None
	start_time = time.time()

	for raw_index, record in iter_sampled_records(dataset_path, max_samples=max_samples, stride=stride):
		total += 1
		expected_format = infer_expected_format(record, dataset_path)
		if first_expected_format is None:
			first_expected_format = expected_format
		assistant_prefix = dataset_native_prefix(expected_format) if assistant_prefix_mode == "dataset-native" else ""

		row: Dict[str, Any] = {
			"dataset_path": str(dataset_path),
			"source_index": raw_index,
			"id": record.get("id", raw_index),
			"expected_format": expected_format,
			"assistant_prefix": assistant_prefix,
		}
		row.update(validate_reference(expected_format, get_reference_answer(record)))
		if row["reference_valid"]:
			reference_valid_count += 1

		try:
			generated = generate_answer(
				model=model,
				processor=processor,
				device=device,
				record=record,
				dataset_path=dataset_path,
				max_new_tokens=max_new_tokens,
				assistant_prefix=assistant_prefix,
			)
			row.update(generated)
			validation = validate_generated_answer(expected_format, row["generated_answer"])
			row.update(validation)
			row["error"] = ""
		except Exception as exc:
			row["human_prompt"] = get_last_human_prompt(record)
			row["reference_answer"] = get_reference_answer(record)
			row["generated_answer"] = ""
			row["parsed_point_count"] = 0
			row["relaxed_point_count"] = 0
			row["format_valid"] = False
			row["trajectory_like"] = False
			row["relaxed_trajectory_like"] = False
			row["relaxed_eight_point"] = False
			row["relaxed_at_least_eight_point"] = False
			row["error"] = str(exc)
			reason_counter[f"generation_error:{type(exc).__name__}"] += 1

		generated_answer = str(row.get("generated_answer", "")).strip()
		if generated_answer:
			non_empty_count += 1
			common_output_counter[generated_answer] += 1
		if generated_answer.lower() in {"trajectory", "trajectory:"}:
			prefix_only_count += 1
		if row["trajectory_like"]:
			trajectory_like_count += 1
		if row["relaxed_trajectory_like"]:
			relaxed_trajectory_like_count += 1
		if row["relaxed_eight_point"]:
			relaxed_eight_point_count += 1
		if row["relaxed_at_least_eight_point"]:
			relaxed_at_least_eight_point_count += 1
		if row["format_valid"]:
			valid_count += 1
		point_count_counter[str(row["parsed_point_count"])] += 1
		rows.append(row)

	with rows_path.open("w", encoding="utf-8") as handle:
		for row in rows:
			handle.write(json.dumps(row, ensure_ascii=False) + "\n")

	denominator = total if total > 0 else 1
	summary = {
		"dataset_path": str(dataset_path),
		"dataset_stem": dataset_stem,
		"model_path": str(Path(model.name_or_path)),
		"sample_count": total,
		"expected_format": first_expected_format or "unknown",
		"assistant_prefix_mode": assistant_prefix_mode,
		"max_new_tokens": max_new_tokens,
		"max_samples": max_samples,
		"stride": stride,
		"non_empty_rate": non_empty_count / denominator,
		"trajectory_like_rate": trajectory_like_count / denominator,
		"relaxed_trajectory_like_rate": relaxed_trajectory_like_count / denominator,
		"relaxed_eight_point_rate": relaxed_eight_point_count / denominator,
		"relaxed_at_least_eight_point_rate": relaxed_at_least_eight_point_count / denominator,
		"prompt_format_valid_rate": valid_count / denominator,
		"prefix_only_rate": prefix_only_count / denominator,
		"reference_valid_rate": reference_valid_count / denominator,
		"point_count_distribution": dict(point_count_counter),
		"top_outputs": [{"text": text, "count": count} for text, count in common_output_counter.most_common(10)],
		"reason_counter": dict(reason_counter),
		"elapsed_seconds": round(time.time() - start_time, 3),
		"rows_path": str(rows_path),
	}
	with summary_path.open("w", encoding="utf-8") as handle:
		json.dump(summary, handle, ensure_ascii=False, indent=2)
		handle.write("\n")
	print(
		f"=== dataset done: path={dataset_path}, samples={total}, format={summary['expected_format']}, "
		f"valid_rate={summary['prompt_format_valid_rate']:.4f}, rows={rows_path}, summary={summary_path} ==="
	)
	return summary


def main() -> None:
	args = parse_args()
	device = resolve_device(args.device)
	output_dir = Path(args.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	processor = AutoProcessor.from_pretrained(
		args.model_path,
		trust_remote_code=True,
		padding_side="right",
		use_fast=False,
	)
	model = AutoModelForImageTextToText.from_pretrained(
		args.model_path,
		dtype=resolve_dtype(args.dtype),
		trust_remote_code=True,
		attn_implementation=args.attn_implementation,
		low_cpu_mem_usage=True,
	)
	model.to(device)
	model.eval()

	summaries: List[Dict[str, Any]] = []
	try:
		for dataset in args.datasets:
			summaries.append(
				evaluate_dataset(
					model=model,
					processor=processor,
					device=device,
					dataset_path=Path(dataset),
					output_dir=output_dir,
					max_samples=args.max_samples,
					stride=args.stride,
					max_new_tokens=args.max_new_tokens,
					assistant_prefix_mode=args.assistant_prefix_mode,
				)
			)
	finally:
		del model
		empty_device_cache()

	aggregate_path = output_dir / "aggregate_summary.json"
	with aggregate_path.open("w", encoding="utf-8") as handle:
		json.dump({"datasets": summaries}, handle, ensure_ascii=False, indent=2)
		handle.write("\n")
	print(f"=== aggregate summary written: {aggregate_path} ===")


if __name__ == "__main__":
	main()