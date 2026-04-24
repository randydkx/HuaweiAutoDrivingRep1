import copy
import gc
import inspect
import json
import math
import os
import random
import re
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from packaging.version import Version
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback

try:
	from peft import PeftModel
except ImportError:
	PeftModel = None

from rope2d import get_rope_index_2, get_rope_index_25, get_rope_index_3

try:
	import moxing as mox
except ImportError:
	mox = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from navsim_data import (
	count_jsonl_records,
	normalize_records_to_jsonl,
	parse_mixing_ratio,
	prepare_mixed_vqa_training_set,
	prepare_supervised_splits,
	prepare_trajectory_eval_split,
)
from qwen_sft.metrics.metric import (
	average_displacement_error,
	evaluate_prediction_pairs,
	final_displacement_error,
	format_metrics,
	parse_planning_output,
	parse_trajectory_points,
)

try:
	import wandb
	WANDB_AVAILABLE = True
except ImportError:
	wandb = None
	WANDB_AVAILABLE = False

WANDB_GLOBAL_STEP_METRIC = "train/global_step"
_WANDB_DEFINED_METRIC_RUN_KEY: Optional[str] = None

try:
	from swift.utils import unwrap_model_for_generation as swift_unwrap_model_for_generation
except ImportError:
	swift_unwrap_model_for_generation = None

DEFAULT_MODEL_PATH = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_TRAIN_JSONL_PATH = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.singleturn_sft.jsonl"
DEFAULT_COC_JSONL_PATH = "/home/ma-user/work/data/navsim_coc_42106_updated.jsonl"
DEFAULT_TRAJECTORY_MIX_TRAIN_PATH = "/home/ma-user/work/data/navsim_traj_85k.train.jsonl"
DEFAULT_TRAJECTORY_EVAL_JSONL_PATH = "/home/ma-user/work/data/navsim_traj_85k.eval.jsonl"
DEFAULT_TRAJECTORY_EVAL_SOURCE_PATH = "/home/ma-user/work/data/navsim_1view_4s_onlytraj_668k.json"
DEFAULT_TRAJECTORY_EVAL_RECORDS = 171
DEFAULT_OUTPUT_DIR = "/cache/output/qwen_vqa_swift_full"
DEFAULT_MAX_TOKENS = 6000
DEFAULT_GENERATION_EVAL_EXAMPLES = 10
DEFAULT_EVAL_GENERATION_MAX_NEW_TOKENS = 256
DEFAULT_STEP_GENERATION_MAX_SAMPLES = 10
DEFAULT_STEP_GENERATION_MAX_NEW_TOKENS = 256
SWIFT_CONVERSION_PROGRESS_INTERVAL = 10000
STRUCTURED_TRAJECTORY_BODY_PATTERN = (
	r"\[\s*(?:\(\s*[-+0-9eE.]+\s*,\s*[-+0-9eE.]+\s*\)\s*"
	r"(?:,\s*\(\s*[-+0-9eE.]+\s*,\s*[-+0-9eE.]+\s*\)\s*)*)?\]"
)
STRICT_TRAJECTORY_OUTPUT_PATTERN = re.compile(
	rf"^\s*(?:trajectory\s*:\s*)?(?P<traj>(?:{STRUCTURED_TRAJECTORY_BODY_PATTERN}|[-+0-9eE.,\s]+))\s*$",
	re.IGNORECASE,
)
MS_SWIFT_QWEN2_5_VL_DEFAULT_SYSTEM = "You are an autonomous driving planning model."
PLANNING_ASSISTANT_PREFIX = "coc:"
TRAJECTORY_ASSISTANT_PREFIX = "trajectory:["
PREPARED_DATA_SCHEMA_VERSION = 3


@dataclass
class TrainConfig:
	model_path: str = DEFAULT_MODEL_PATH
	train_jsonl_path: str = DEFAULT_TRAIN_JSONL_PATH
	output_dir: str = DEFAULT_OUTPUT_DIR
	dataset_name: str = "recogdrive"
	task_name: str = "vqa"
	waypoint_count: int = 8
	split_mode: str = "interval"
	split_interval: int = 500
	train_split_path: str = ""
	eval_split_path: str = ""
	mixing_ratio: str = ""
	mix_traj_source_path: str = ""
	mix_traj_source_pre_split: bool = False
	trajectory_eval_source_path: str = ""
	trajectory_eval_jsonl_path: str = ""
	trajectory_eval_split_interval: int = 500
	trajectory_eval_max_samples: int = 0
	train_traj_first_steps: int = 0
	tuner_type: str = "full"
	per_device_train_batch_size: int = 1
	per_device_eval_batch_size: int = 1
	gradient_accumulation_steps: int = 4
	epochs: int = 1
	learning_rate: float = 5e-6
	weight_decay: float = 0.01
	warmup_ratio: float = 0.05
	max_grad_norm: float = 0.1
	dataloader_num_workers: int = 4
	logging_steps: int = 10
	eval_steps: int = 1000
	save_steps: int = 5000
	save_total_limit: int = 10
	save_strategy: str = "steps"
	save_only_model: bool = False
	eval_ratio: float = 0.01
	max_evaluation_examples: int = 2000
	max_steps: int = -1
	seed: int = 42
	bf16: bool = True
	attn_implementation: str = "sdpa"
	optim: str = "adamw_torch"
	report_to: str = "wandb"
	data_root: str = ""
	sampling_rate: float = 1.0
	deepspeed_config: str = ""
	freeze_vision: bool = False
	use_fsdp: bool = True
	fsdp_mode: str = "shard_grad_op"
	fsdp_backward_prefetch: str = "backward_pre"
	fsdp_forward_prefetch: bool = False
	fsdp_limit_all_gathers: bool = True
	fsdp_use_orig_params: bool = True
	fsdp_cpu_ram_efficient_loading: bool = False
	fsdp_sync_module_states: bool = True
	fsdp_activation_checkpointing: bool = False
	fsdp_state_dict_type: str = "SHARDED_STATE_DICT"
	merge_final_fsdp_weights: bool = True
	fsdp_transformer_layer_cls_to_wrap: Tuple[str, ...] = (
		"Qwen2_5_VLDecoderLayer",
		"Qwen2_5_VLVisionBlock",
	)
	max_length: int = DEFAULT_MAX_TOKENS
	max_generation_evaluation_examples: int = DEFAULT_GENERATION_EVAL_EXAMPLES
	generation_max_new_tokens: int = DEFAULT_EVAL_GENERATION_MAX_NEW_TOKENS
	step_generation_max_samples: int = DEFAULT_STEP_GENERATION_MAX_SAMPLES
	step_generation_max_new_tokens: int = DEFAULT_STEP_GENERATION_MAX_NEW_TOKENS
	train_generation_eval_max_samples: int = 0
	dataset_num_proc: int = 1
	gradient_checkpointing: bool = True
	ddp_backend: str = "hccl"
	lr_scheduler_type: str = "cosine"
	logging_dir: Optional[str] = None
	resume_from_checkpoint: Optional[str] = None
	auto_resume: bool = True
	wandb_run_id: Optional[str] = None
	wandb_resume: Optional[str] = None
	wandb_prediction_table_rows: int = 20

	def to_dict(self) -> Dict[str, Any]:
		return asdict(self)


def parse_bool_env(name: str, default: bool) -> bool:
	value = os.environ.get(name)
	if value is None:
		return default
	return value.strip().lower() in {"1", "true", "yes", "on"}


def normalize_optional_env_var(name: str) -> Optional[str]:
	value = os.environ.get(name)
	if value is None:
		return None
	stripped = value.strip()
	if not stripped:
		os.environ.pop(name, None)
		return None
	os.environ[name] = stripped
	return stripped


def register_resume_safe_globals() -> None:
	add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
	if add_safe_globals is None:
		return

	safe_globals: List[Any] = []
	try:
		from deepspeed.runtime.fp16.loss_scaler import DynamicLossScaler, LossScaler

		safe_globals.extend([LossScaler, DynamicLossScaler])
	except ImportError:
		pass

	try:
		from deepspeed.runtime.zero.config import ZeroStageEnum

		safe_globals.append(ZeroStageEnum)
	except ImportError:
		pass

	try:
		from deepspeed.utils.tensor_fragment import fragment_address

		safe_globals.append(fragment_address)
	except ImportError:
		pass

	try:
		from torch_npu.utils.storage import _rebuild_npu_tensor

		safe_globals.append(_rebuild_npu_tensor)
	except ImportError:
		pass

	if safe_globals:
		add_safe_globals(safe_globals)


def is_rank_zero() -> bool:
	return int(os.environ.get("RANK", "0")) == 0


def distributed_barrier_if_initialized() -> None:
	if not torch.distributed.is_available() or not torch.distributed.is_initialized():
		return
	torch.distributed.barrier()


def wait_for_file(path: Path, timeout_seconds: int = 600) -> None:
	start = time.time()
	while time.time() - start < timeout_seconds:
		if path.exists() and path.stat().st_size > 0:
			return
		time.sleep(2)
	raise TimeoutError(f"Timed out waiting for file: {path}")


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		for row in rows:
			handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
	with path.open("r", encoding="utf-8") as handle:
		return [json.loads(line) for line in handle if line.strip()]


def path_has_records(path: Optional[Path]) -> bool:
	return path is not None and path.is_file() and path.stat().st_size > 0


def requires_nonempty_traj_mix_component(config: TrainConfig) -> bool:
	if config.task_name != "vqa" or not config.mixing_ratio:
		return False
	try:
		_vqa_ratio, traj_ratio = parse_mixing_ratio(config.mixing_ratio)
	except ValueError:
		return False
	return traj_ratio > 0


def use_trajectory_eval_as_validation(config: TrainConfig, prepared_paths: Dict[str, Path]) -> bool:
	if config.task_name != "vqa":
		return False
	if prepared_paths.get("trajectory_eval_swift_path") is None:
		return False
	if not config.mixing_ratio:
		return True
	try:
		_vqa_ratio, traj_ratio = parse_mixing_ratio(config.mixing_ratio)
	except ValueError:
		return False
	return traj_ratio == 0


def write_json(path: Path, payload: Dict[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(payload, handle, ensure_ascii=False, indent=2)
		handle.write("\n")


def read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
	if not path.is_file():
		return None
	try:
		with path.open("r", encoding="utf-8") as handle:
			payload = json.load(handle)
	except (OSError, json.JSONDecodeError):
		return None
	if not isinstance(payload, dict):
		return None
	return payload


def append_jsonl_record(path: Path, row: Dict[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("a", encoding="utf-8") as handle:
		handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_numeric_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
	formatted: Dict[str, Any] = {}
	for key, value in metrics.items():
		if isinstance(value, float):
			formatted[key] = round(value, 6)
		else:
			formatted[key] = value
	return formatted


def get_prepared_data_signature() -> Dict[str, Any]:
	return {
		"schema_version": PREPARED_DATA_SCHEMA_VERSION,
		"default_system_prompt": MS_SWIFT_QWEN2_5_VL_DEFAULT_SYSTEM,
		"trajectory_assistant_prefix": TRAJECTORY_ASSISTANT_PREFIX,
		"trajectory_coordinate_format": "signed_decimals_2dp_no_integer_padding",
		"swift_jsonl_schema": "string_messages_with_top_level_media",
	}


def prepared_data_signature_matches(manifest_path: Path) -> bool:
	manifest = read_json_if_exists(manifest_path)
	if manifest is None:
		return False
	return manifest.get("prepared_data_signature") == get_prepared_data_signature()


def compute_generation_sample_seed(base_seed: int, label: str, global_step: int) -> int:
	label_seed = sum((index + 1) * ord(character) for index, character in enumerate(label))
	return int(base_seed) + int(global_step) * 1009 + label_seed


def select_generation_eval_records(
	records: List[Dict[str, Any]],
	max_samples: int,
	seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
	total_records = len(records)
	if max_samples <= 0 or total_records <= max_samples:
		return records, {
			"sample_pool_size": total_records,
			"selected_sample_count": total_records,
			"sample_selection_seed": seed,
			"sample_selection_mode": "all",
		}

	rng = random.Random(seed)
	selected_indices = sorted(rng.sample(range(total_records), max_samples))
	selected_records = [records[index] for index in selected_indices]
	return selected_records, {
		"sample_pool_size": total_records,
		"selected_sample_count": len(selected_records),
		"sample_selection_seed": seed,
		"sample_selection_mode": "random_without_replacement",
		"selected_sample_ids": [str(record.get("id")) for record in selected_records[: min(20, len(selected_records))]],
	}


def is_wandb_scalar(value: Any) -> bool:
	return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def get_active_wandb_run():
	if not WANDB_AVAILABLE:
		return None
	return getattr(wandb, "run", None)


def ensure_wandb_metric_definitions(run=None) -> None:
	global _WANDB_DEFINED_METRIC_RUN_KEY
	if run is None:
		run = get_active_wandb_run()
	if run is None or not hasattr(run, "define_metric"):
		return
	run_key = str(getattr(run, "id", "") or id(run))
	if _WANDB_DEFINED_METRIC_RUN_KEY == run_key:
		return
	run.define_metric(WANDB_GLOBAL_STEP_METRIC)
	run.define_metric("evaluation/*", step_metric=WANDB_GLOBAL_STEP_METRIC)
	run.define_metric("generation_eval/*", step_metric=WANDB_GLOBAL_STEP_METRIC)
	_WANDB_DEFINED_METRIC_RUN_KEY = run_key


def log_wandb_metrics(metrics: Dict[str, Any], step: int) -> None:
	run = get_active_wandb_run()
	if run is None:
		return
	ensure_wandb_metric_definitions(run)
	payload = {key: value for key, value in metrics.items() if is_wandb_scalar(value)}
	if not payload:
		return
	payload[WANDB_GLOBAL_STEP_METRIC] = int(step)
	run.log(payload)


def build_wandb_metric_namespace_payload(
	namespace: str,
	label: str,
	metrics: Dict[str, Any],
) -> Dict[str, Any]:
	return {f"{namespace}/{label}/{key}": value for key, value in metrics.items()}


def build_wandb_prediction_table(
	label: str,
	prediction_rows: List[Dict[str, Any]],
	limit: int,
):
	run = get_active_wandb_run()
	if run is None:
		return None
	table = wandb.Table(columns=["evaluation_label", "id", "prompt", "prediction", "reference", "ade", "fde", "image"])
	for row in list(prediction_rows)[:limit]:
		table.add_data(
			label,
			row.get("id"),
			row.get("human_prompt"),
			row.get("generated_answer"),
			row.get("reference_answer"),
			row.get("ade"),
			row.get("fde"),
			json.dumps(row.get("image"), ensure_ascii=False),
		)
	return table


def parse_global_step(record: Dict[str, Any]) -> Optional[int]:
	step = record.get("step")
	if isinstance(step, (int, float)):
		return int(step)

	global_step = record.get("global_step")
	if isinstance(global_step, (int, float)):
		return int(global_step)

	progress = record.get("global_step/max_steps")
	if isinstance(progress, str) and "/" in progress:
		current_step = progress.split("/", 1)[0].strip()
		try:
			return int(float(current_step))
		except ValueError:
			return None
	return None


def is_eval_record(record: Dict[str, Any]) -> bool:
	return any(key.startswith("eval_") for key in record)


def load_log_history_rows(logging_path: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
	rows = read_jsonl(logging_path)
	summary_row = next((row for row in reversed(rows) if isinstance(row.get("log_history"), list)), None)
	if summary_row is not None:
		return list(summary_row["log_history"]), summary_row
	return rows, None


def get_reference_answer(conversations: List[Dict[str, Any]]) -> str:
	for turn in reversed(conversations):
		if turn.get("from") == "gpt":
			return turn.get("value", "")
	return ""


def get_last_human_prompt(conversations: List[Dict[str, Any]]) -> str:
	for turn in reversed(conversations):
		if turn.get("from") == "human":
			return turn.get("value", "")
	return ""


def prepare_generation_source(
	sample: Dict[str, Any],
	assistant_prefix: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, str]:
	prepared = copy.deepcopy(sample)
	conversations = copy.deepcopy(prepared.get("conversations", []))
	reference = get_reference_answer(conversations)
	if conversations and conversations[-1].get("from") == "gpt":
		conversations.pop()
	if assistant_prefix:
		conversations.append({"from": "gpt", "value": assistant_prefix})
	prepared["conversations"] = conversations
	return prepared, get_last_human_prompt(conversations), reference


def resolve_generation_assistant_prefix(metric_mode: str) -> Optional[str]:
	normalized_metric_mode = str(metric_mode).strip().lower()
	if normalized_metric_mode == "planning":
		return PLANNING_ASSISTANT_PREFIX
	if normalized_metric_mode == "trajectory":
		return None
	return None


def format_generation_text_for_metrics(generated_text: str, assistant_prefix: Optional[str]) -> str:
	if not assistant_prefix:
		return generated_text.strip()
	stripped_text = generated_text.strip()
	if not stripped_text:
		return assistant_prefix
	stripped_lower = stripped_text.lower()
	if stripped_lower.startswith(assistant_prefix.lower()):
		return stripped_text
	if assistant_prefix == PLANNING_ASSISTANT_PREFIX:
		return f"{assistant_prefix}{stripped_text}"
	if assistant_prefix == TRAJECTORY_ASSISTANT_PREFIX:
		if stripped_lower.startswith("trajectory:"):
			suffix = stripped_text[len("trajectory:"):].lstrip()
			if suffix.startswith("["):
				return f"trajectory:{suffix}"
			if suffix.startswith("("):
				return f"trajectory:[{suffix}"
			return f"{assistant_prefix}{suffix}"
		if stripped_text.startswith("["):
			return f"trajectory:{stripped_text}"
		if stripped_text.startswith("("):
			return f"trajectory:[{stripped_text}"
	return f"{assistant_prefix}{stripped_text}"


def get_generation_device() -> torch.device:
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


def load_obs_image(path: str) -> Image.Image:
	image = Image.open(BytesIO(_load_obs_bytes(path)))
	image = ImageOps.exif_transpose(image)
	return image.convert("RGB")


def materialize_generation_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	resolved_messages: List[Dict[str, Any]] = []
	for message in messages:
		resolved_message = copy.deepcopy(message)
		content = resolved_message.get("content", [])
		if isinstance(content, str):
			resolved_message["content"] = [{"type": "text", "text": content}]
			resolved_messages.append(resolved_message)
			continue
		resolved_content: List[Dict[str, Any]] = []
		for element in content:
			resolved_element = copy.deepcopy(element)
			image_path = resolved_element.get("image")
			video_path = resolved_element.get("video")
			if isinstance(image_path, str) and image_path.startswith("obs://"):
				resolved_element["image"] = load_obs_image(image_path)
			elif isinstance(video_path, str) and video_path.startswith("obs://"):
				raise ValueError(f"obs video is not supported in generation export: {video_path}")
			resolved_content.append(resolved_element)
		resolved_message["content"] = resolved_content
		resolved_messages.append(resolved_message)
	return resolved_messages


def ensure_default_system_message(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
	if not messages or messages[0].get("role") == "system":
		return messages
	# Match ms-swift's qwen2_5_vl default system to remove train/infer drift.
	return [
		{
			"role": "system",
			"content": MS_SWIFT_QWEN2_5_VL_DEFAULT_SYSTEM,
		},
		*messages,
	]


def normalize_non_user_message_content(role: str, text: Any) -> str:
	if isinstance(text, str):
		return text
	if isinstance(text, list):
		text_parts: List[str] = []
		for element in text:
			if not isinstance(element, dict):
				text_parts.append(str(element))
				continue
			if element.get("type") != "text":
				raise ValueError(f"{role} messages must be text-only, got: {element}")
			text_parts.append(str(element.get("text", "")))
		return "\n".join(part for part in text_parts if part)
	return str(text)


def prepare_generation_inputs(
	processor: AutoProcessor,
	sample: Dict[str, Any],
	device: torch.device,
	assistant_prefix: Optional[str] = None,
) -> Dict[str, Any]:
	messages = build_messages(sample, sample.get("data_path", ""))
	messages = materialize_generation_messages(messages)
	apply_chat_template_kwargs = {
		"add_generation_prompt": not assistant_prefix,
		"tokenize": True,
		"return_dict": True,
		"return_tensors": "pt",
		"video_fps": 2,
	}
	if assistant_prefix:
		apply_chat_template_kwargs["continue_final_message"] = True
	try:
		prepared = processor.apply_chat_template(messages, **apply_chat_template_kwargs)
	except TypeError:
		apply_chat_template_kwargs.pop("continue_final_message", None)
		prepared = processor.apply_chat_template(messages, **apply_chat_template_kwargs)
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


def resolve_generation_stop_token_ids(processor: AutoProcessor) -> Tuple[Optional[List[int]], Optional[int]]:
	tokenizer = processor.tokenizer
	pad_token_id = getattr(tokenizer, "pad_token_id", None)
	candidate_ids: List[int] = []
	for token_id in [
		getattr(tokenizer, "eos_token_id", None),
		tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None,
	]:
		if isinstance(token_id, int) and token_id >= 0 and token_id not in candidate_ids:
			candidate_ids.append(token_id)
	return candidate_ids or None, pad_token_id if isinstance(pad_token_id, int) and pad_token_id >= 0 else None


def build_min_generation_target_text(
	metric_mode: str,
	expected_waypoint_count: int,
) -> Optional[Tuple[str, str, int]]:
	normalized_metric_mode = str(metric_mode).strip().lower()
	if expected_waypoint_count <= 0:
		return None

	trajectory_text = "trajectory:[" + ",".join(["(+0.00,+0.00)"] * expected_waypoint_count) + "]"
	if normalized_metric_mode == "trajectory":
		return TRAJECTORY_ASSISTANT_PREFIX, trajectory_text, 6
	if normalized_metric_mode == "planning":
		# Use a short but valid planning line, then leave a little slack for wording/tokenization variance.
		return PLANNING_ASSISTANT_PREFIX, f"coc:keep lane\n{trajectory_text}", 8
	return None


def estimate_generation_min_new_tokens(
	processor: AutoProcessor,
	metric_mode: str,
	expected_waypoint_count: int,
) -> Optional[int]:
	template = build_min_generation_target_text(metric_mode, expected_waypoint_count)
	if template is None:
		return None

	assistant_prefix, full_target_text, slack_tokens = template
	tokenizer = processor.tokenizer
	try:
		prefix_token_count = len(tokenizer.encode(assistant_prefix, add_special_tokens=False))
		full_target_token_count = len(tokenizer.encode(full_target_text, add_special_tokens=False))
	except Exception:
		return None
	if full_target_token_count <= prefix_token_count:
		return None
	return max(0, full_target_token_count - prefix_token_count - slack_tokens)


def get_generation_min_new_tokens(
	processor: AutoProcessor,
	metric_mode: str,
	expected_waypoint_count: int,
	max_new_tokens: int,
) -> int:
	if max_new_tokens <= 1:
		return 0
	normalized_metric_mode = str(metric_mode).strip().lower()
	if normalized_metric_mode == "trajectory":
		return 0
	elif normalized_metric_mode == "planning":
		target_min_new_tokens = max(48, expected_waypoint_count * 8)
	else:
		target_min_new_tokens = 0
	tokenizer_aware_target = estimate_generation_min_new_tokens(
		processor=processor,
		metric_mode=metric_mode,
		expected_waypoint_count=expected_waypoint_count,
	)
	if tokenizer_aware_target is not None:
		target_min_new_tokens = max(target_min_new_tokens, tokenizer_aware_target)
	return min(max_new_tokens - 1, target_min_new_tokens)


def build_generation_kwargs(
	processor: AutoProcessor,
	metric_mode: str,
	expected_waypoint_count: int,
	max_new_tokens: int,
) -> Dict[str, Any]:
	if str(metric_mode).strip().lower() == "trajectory":
		max_new_tokens = max(max_new_tokens, 128)
	eos_token_ids, pad_token_id = resolve_generation_stop_token_ids(processor)
	generation_kwargs: Dict[str, Any] = {
		"max_new_tokens": max_new_tokens,
		"do_sample": False,
		"num_beams": 1,
		"use_cache": True,
		# Avoid inheriting the checkpoint's repetition penalty for structured numeric output.
		"repetition_penalty": 1.0,
	}
	min_new_tokens = get_generation_min_new_tokens(
		processor=processor,
		metric_mode=metric_mode,
		expected_waypoint_count=expected_waypoint_count,
		max_new_tokens=max_new_tokens,
	)
	if min_new_tokens > 0:
		generation_kwargs["min_new_tokens"] = min_new_tokens
	if eos_token_ids:
		generation_kwargs["eos_token_id"] = eos_token_ids[0] if len(eos_token_ids) == 1 else eos_token_ids
	if pad_token_id is not None:
		generation_kwargs["pad_token_id"] = pad_token_id
	return generation_kwargs


def is_generation_output_valid(
	generated_text: str,
	metric_mode: str,
	expected_waypoint_count: int,
) -> bool:
	normalized_metric_mode = str(metric_mode).strip().lower()
	if normalized_metric_mode == "trajectory":
		return len(extract_relaxed_trajectory_points(generated_text)) == expected_waypoint_count
	if normalized_metric_mode == "planning":
		parsed = parse_planning_output(generated_text)
		trajectory = parsed.get("trajectory") if isinstance(parsed, dict) else None
		return bool(parsed.get("is_valid")) and isinstance(trajectory, list) and len(trajectory) == expected_waypoint_count
	return bool(str(generated_text).strip())


def build_generation_attempts(
	processor: AutoProcessor,
	metric_mode: str,
	expected_waypoint_count: int,
	max_new_tokens: int,
) -> List[Dict[str, Any]]:
	normalized_metric_mode = str(metric_mode).strip().lower()
	base_kwargs = build_generation_kwargs(
		processor=processor,
		metric_mode=metric_mode,
		expected_waypoint_count=expected_waypoint_count,
		max_new_tokens=max_new_tokens,
	)
	default_prefix = resolve_generation_assistant_prefix(metric_mode)
	if normalized_metric_mode != "trajectory":
		return [{
			"name": "primary",
			"assistant_prefix": default_prefix,
			"generation_kwargs": base_kwargs,
		}]

	fallback_min_new_tokens = estimate_generation_min_new_tokens(
		processor=processor,
		metric_mode=metric_mode,
		expected_waypoint_count=expected_waypoint_count,
	)
	if fallback_min_new_tokens is None:
		fallback_min_new_tokens = max(64, expected_waypoint_count * 8)
	fallback_min_new_tokens = min(
		int(base_kwargs["max_new_tokens"]) - 1,
		max(1, int(fallback_min_new_tokens)),
	)

	attempts: List[Dict[str, Any]] = [
		{
			"name": "trajectory_no_prefix",
			"assistant_prefix": None,
			"generation_kwargs": dict(base_kwargs),
		},
	]

	min_retry_kwargs = dict(base_kwargs)
	min_retry_kwargs["min_new_tokens"] = fallback_min_new_tokens
	attempts.append(
		{
			"name": "trajectory_no_prefix_min_tokens",
			"assistant_prefix": None,
			"generation_kwargs": min_retry_kwargs,
		}
	)
	attempts.append(
		{
			"name": "trajectory_prefill_min_tokens",
			"assistant_prefix": TRAJECTORY_ASSISTANT_PREFIX,
			"generation_kwargs": dict(min_retry_kwargs),
		}
	)
	return attempts


def generate_sample_answer(
	model,
	processor: AutoProcessor,
	sample: Dict[str, Any],
	device: torch.device,
	metric_mode: str,
	expected_waypoint_count: int,
	max_new_tokens: int,
	generation_template: Optional[Any] = None,
) -> Dict[str, Any]:
	human_prompt = get_last_human_prompt(sample.get("conversations", []))
	reference = get_reference_answer(sample.get("conversations", []))
	last_result: Dict[str, Any] = {
		"human_prompt": human_prompt,
		"reference_answer": reference,
		"generated_answer": "",
		"generated_token_count": 0,
		"assistant_prefix_used": None,
		"generation_attempt": "none",
		"error": None,
	}

	for attempt in build_generation_attempts(
		processor=processor,
		metric_mode=metric_mode,
		expected_waypoint_count=expected_waypoint_count,
		max_new_tokens=max_new_tokens,
	):
		assistant_prefix = attempt["assistant_prefix"]
		try:
			source, _, reference = prepare_generation_source(sample, assistant_prefix=assistant_prefix)
			inputs = prepare_generation_inputs(processor, source, device, assistant_prefix=assistant_prefix)
			with torch.inference_mode():
				if generation_template is not None and hasattr(generation_template, "generate"):
					generated_ids = generation_template.generate(
						model,
						**inputs,
						synced_gpus=False,
						**attempt["generation_kwargs"],
					)
				else:
					generated_ids = model.generate(
						**inputs,
						synced_gpus=False,
						**attempt["generation_kwargs"],
					)
			prompt_len = inputs["input_ids"].shape[-1]
			generated_token_count = int(generated_ids.shape[-1] - prompt_len)
			generated_answer = processor.tokenizer.decode(
				generated_ids[0, prompt_len:],
				skip_special_tokens=True,
			).strip()
			generated_answer = format_generation_text_for_metrics(generated_answer, assistant_prefix)
			last_result = {
				"human_prompt": human_prompt,
				"reference_answer": reference,
				"generated_answer": generated_answer,
				"generated_token_count": generated_token_count,
				"assistant_prefix_used": assistant_prefix,
				"generation_attempt": attempt["name"],
				"error": None,
			}
			if is_generation_output_valid(generated_answer, metric_mode, expected_waypoint_count):
				return last_result
			last_result["error"] = f"invalid_output_after_{attempt['name']}"
		except Exception as exc:
			last_result = {
				"human_prompt": human_prompt,
				"reference_answer": reference,
				"generated_answer": "",
				"generated_token_count": 0,
				"assistant_prefix_used": assistant_prefix,
				"generation_attempt": attempt["name"],
				"error": str(exc),
			}

	return last_result


def load_generation_checkpoint(summary_row: Optional[Dict[str, Any]], output_dir: Path) -> Optional[Path]:
	for key in ["last_model_checkpoint", "best_model_checkpoint"]:
		if summary_row is not None and summary_row.get(key):
			path = Path(str(summary_row[key]))
			if path.exists():
				return path
	checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: path.name)
	if checkpoints:
		return checkpoints[-1]
	return None


def has_saved_online_generation_results(output_dir: Path, targets: List[Dict[str, Any]]) -> bool:
	if parse_bool_env("FORCE_POST_TRAIN_EXPORT_RELOAD", False):
		return False
	if not targets:
		return False
	evaluation_dir = output_dir / "evaluation"
	if not evaluation_dir.is_dir():
		return False
	for target in targets:
		label = str(target.get("label") or "").strip()
		if not label:
			return False
		if read_json_if_exists(evaluation_dir / f"latest_{label}_metrics.json") is None:
			return False
		if not path_has_records(evaluation_dir / f"latest_{label}_generations.jsonl"):
			return False
	return True


def load_generation_model_for_export(config: TrainConfig, checkpoint_path: Path):
	load_kwargs = {
		"dtype": torch.bfloat16 if config.bf16 else torch.float32,
		"trust_remote_code": True,
		"low_cpu_mem_usage": True,
		"attn_implementation": config.attn_implementation,
	}

	def _load_base_model(model_path: Path | str):
		try:
			return AutoModelForImageTextToText.from_pretrained(str(model_path), **load_kwargs)
		except Exception as exc:
			if "low_cpu_mem_usage" not in str(exc):
				raise
			fallback_kwargs = dict(load_kwargs)
			fallback_kwargs.pop("low_cpu_mem_usage", None)
			return AutoModelForImageTextToText.from_pretrained(str(model_path), **fallback_kwargs)

	if (checkpoint_path / "adapter_config.json").is_file():
		if PeftModel is None:
			raise ImportError("peft is required to load adapter-only checkpoints for export")
		base_model = _load_base_model(config.model_path)
		try:
			return PeftModel.from_pretrained(base_model, str(checkpoint_path), is_trainable=False)
		except Exception as exc:
			if "low_cpu_mem_usage" not in str(exc):
				raise
			return PeftModel.from_pretrained(base_model, str(checkpoint_path))

	return _load_base_model(checkpoint_path)


def export_generation_results(
	config: TrainConfig,
	run_name: str,
	prepared_paths: Dict[str, Path],
	summary_row: Optional[Dict[str, Any]],
	evaluation_rows: List[Dict[str, Any]],
) -> None:
	if not is_rank_zero() or config.max_generation_evaluation_examples <= 0:
		return

	online_targets = [
		target for target in get_generation_eval_targets(config, prepared_paths, online=True)
		if Path(target["path"]).exists()
	]
	if has_saved_online_generation_results(Path(config.output_dir), online_targets):
		print(
			"=== 跳过训练后 checkpoint 重载生成导出：已存在训练阶段 generation 结果；"
			"如需强制重载导出，请设置 FORCE_POST_TRAIN_EXPORT_RELOAD=true ==="
		)
		return

	checkpoint_path = load_generation_checkpoint(summary_row, Path(config.output_dir))
	if checkpoint_path is None:
		print("=== 跳过生成式评估导出：未找到可用 checkpoint ===")
		return

	eval_split_path = prepared_paths["eval_split_path"]
	if not eval_split_path.exists() or eval_split_path.stat().st_size == 0:
		print(f"=== 跳过生成式评估导出：未找到 eval split {eval_split_path} ===")
		return

	step = evaluation_rows[-1]["global_step"] if evaluation_rows else 0
	evaluation_name = (
		evaluation_rows[-1]["evaluation_name"] if evaluation_rows else f"eval_0000_step_{step}"
	)
	eval_records = read_jsonl(eval_split_path)
	selection_seed = compute_generation_sample_seed(config.seed, "latest_evaluation_export", step)
	eval_records, _selection_metadata = select_generation_eval_records(
		records=eval_records,
		max_samples=config.max_generation_evaluation_examples,
		seed=selection_seed,
	)
	if not eval_records:
		print("=== 跳过生成式评估导出：eval split 为空 ===")
		return

	gc.collect()
	empty_device_cache()
	device = get_generation_device()
	eval_metric_mode = ""
	if config.task_name == "coc":
		eval_metric_mode = "planning"
	elif config.task_name in {"traj", "trajectory"}:
		eval_metric_mode = "trajectory"
	processor = AutoProcessor.from_pretrained(
		config.model_path,
		trust_remote_code=True,
		padding_side="right",
		use_fast=False,
	)
	model = load_generation_model_for_export(config, checkpoint_path)
	model.to(device)
	model.eval()
	generation_rows: List[Dict[str, Any]] = []
	for sample in eval_records:
		try:
			generation_result = generate_sample_answer(
				model=model,
				processor=processor,
				sample=sample,
				device=device,
				metric_mode=eval_metric_mode,
				expected_waypoint_count=config.waypoint_count,
				max_new_tokens=config.generation_max_new_tokens,
			)
			generation_rows.append(
				{
					"id": sample.get("id"),
					"global_step": step,
					"run_name": run_name,
					"human_prompt": generation_result["human_prompt"],
					"reference_answer": generation_result["reference_answer"],
					"generated_answer": generation_result["generated_answer"],
					"generated_token_count": generation_result["generated_token_count"],
					"generation_attempt": generation_result["generation_attempt"],
					"assistant_prefix_used": generation_result["assistant_prefix_used"],
					"image": sample.get("image"),
					"video": sample.get("video"),
				}
			)
		except Exception as exc:
			generation_rows.append(
				{
					"id": sample.get("id"),
					"global_step": step,
					"run_name": run_name,
					"human_prompt": "",
					"reference_answer": get_reference_answer(sample.get("conversations", [])),
					"generated_answer": "",
					"image": sample.get("image"),
					"video": sample.get("video"),
					"error": str(exc),
				}
			)

	evaluation_dir = Path(config.output_dir) / "evaluation"
	generations_path = evaluation_dir / f"{evaluation_name}_generations.jsonl"
	write_jsonl(generations_path, generation_rows)
	write_jsonl(evaluation_dir / "latest_evaluation_generations.jsonl", generation_rows)

	if evaluation_rows:
		evaluation_rows[-1]["generated_examples"] = len(generation_rows)
		evaluation_rows[-1]["generations_path"] = str(generations_path)
		write_json(evaluation_dir / f"{evaluation_name}_metrics.json", evaluation_rows[-1])
		write_json(evaluation_dir / "latest_evaluation_metrics.json", evaluation_rows[-1])

	del model
	gc.collect()
	empty_device_cache()
	print(
		f"=== 生成式评估结果已导出: file={generations_path}, samples={len(generation_rows)}, checkpoint={checkpoint_path} ==="
	)


def normalize_trajectory_points(
	points: Optional[List[Tuple[float, float]]],
	expected_waypoint_count: int,
) -> List[Tuple[float, float]]:
	if not points or len(points) != expected_waypoint_count:
		return []
	return [(float(x_value), float(y_value)) for x_value, y_value in points]


def extract_relaxed_trajectory_points(text: str) -> List[Tuple[float, float]]:
	if not isinstance(text, str):
		return []

	stripped_text = text.strip()
	if not stripped_text:
		return []

	parsed = parse_planning_output(stripped_text)
	trajectory = parsed.get("trajectory") if isinstance(parsed, dict) else None
	if trajectory and stripped_text.lower().startswith("coc:"):
		return [(float(x_value), float(y_value)) for x_value, y_value in trajectory]

	match = STRICT_TRAJECTORY_OUTPUT_PATTERN.fullmatch(stripped_text)
	if match is None:
		return []
	strict_points = parse_trajectory_points(match.group("traj").strip())
	if not strict_points:
		return []
	return [(float(x_value), float(y_value)) for x_value, y_value in strict_points]


def extract_eval_trajectory_points(text: str, expected_waypoint_count: int) -> List[Tuple[float, float]]:
	strict_points = extract_relaxed_trajectory_points(text)
	return normalize_trajectory_points(strict_points, expected_waypoint_count)


def summarize_trajectory_metrics(
	generation_rows: List[Dict[str, Any]],
	expected_waypoint_count: int,
) -> Dict[str, Any]:
	total_count = len(generation_rows)
	valid_prediction_count = 0
	valid_reference_count = 0
	waypoint_match_count = 0
	scored_pair_count = 0
	ade_values: List[float] = []
	fde_values: List[float] = []

	for row in generation_rows:
		raw_prediction_points = extract_relaxed_trajectory_points(row.get("generated_answer", ""))
		raw_reference_points = extract_relaxed_trajectory_points(row.get("reference_answer", ""))
		prediction_is_valid = len(raw_prediction_points) == expected_waypoint_count
		reference_is_valid = len(raw_reference_points) == expected_waypoint_count
		prediction_points = normalize_trajectory_points(raw_prediction_points, expected_waypoint_count)
		reference_points = normalize_trajectory_points(raw_reference_points, expected_waypoint_count)
		if prediction_is_valid:
			valid_prediction_count += 1
		if reference_is_valid:
			valid_reference_count += 1
		if prediction_is_valid:
			waypoint_match_count += 1
		ade = average_displacement_error(prediction_points, reference_points) if prediction_is_valid and reference_is_valid else None
		fde = final_displacement_error(prediction_points, reference_points) if prediction_is_valid and reference_is_valid else None
		if ade is not None:
			scored_pair_count += 1
			ade_values.append(float(ade))
		if fde is not None:
			fde_values.append(float(fde))

	if total_count == 0:
		return {
			"sample_count": 0,
			"prediction_valid_count": 0,
			"reference_valid_count": 0,
			"scored_pair_count": 0,
			"scored_pair_rate": 0.0,
			"valid_format_rate": 0.0,
			"reference_valid_rate": 0.0,
			"waypoint_count_accuracy": 0.0,
			"trajectory_ade": None,
			"trajectory_fde": None,
		}

	return {
		"sample_count": total_count,
		"prediction_valid_count": valid_prediction_count,
		"reference_valid_count": valid_reference_count,
		"scored_pair_count": scored_pair_count,
		"scored_pair_rate": scored_pair_count / total_count,
		"valid_format_rate": valid_prediction_count / total_count,
		"reference_valid_rate": valid_reference_count / total_count,
		"waypoint_count_accuracy": waypoint_match_count / total_count,
		"trajectory_ade": sum(ade_values) / len(ade_values) if ade_values else None,
		"trajectory_fde": sum(fde_values) / len(fde_values) if fde_values else None,
	}


def get_generation_eval_targets(
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
	online: bool = False,
) -> List[Dict[str, Any]]:
	def resolve_max_samples(configured_max_samples: int) -> int:
		if not online:
			return configured_max_samples
		if configured_max_samples > 0:
			if config.step_generation_max_samples > 0:
				return min(configured_max_samples, config.step_generation_max_samples)
			return configured_max_samples
		return config.step_generation_max_samples

	generation_max_new_tokens = (
		config.step_generation_max_new_tokens if online else config.generation_max_new_tokens
	)
	targets: List[Dict[str, Any]] = []

	def append_target(target: Optional[Dict[str, Any]]) -> None:
		if target is None:
			return
		if online and int(target.get("max_samples") or 0) <= 0:
			return
		targets.append(target)

	if config.train_generation_eval_max_samples > 0:
		train_target: Optional[Dict[str, Any]] = None
		if config.task_name == "coc":
			train_target = {
				"label": "task_train_fit",
				"path": prepared_paths["train_split_path"],
				"metric_mode": "planning",
				"max_samples": resolve_max_samples(config.train_generation_eval_max_samples),
				"generation_max_new_tokens": generation_max_new_tokens,
			}
		elif config.task_name in {"traj", "trajectory"}:
			train_target = {
				"label": "task_train_fit",
				"path": prepared_paths["train_split_path"],
				"metric_mode": "trajectory",
				"max_samples": resolve_max_samples(config.train_generation_eval_max_samples),
				"generation_max_new_tokens": generation_max_new_tokens,
			}
		elif config.task_name == "vqa":
			traj_train_path = prepared_paths.get("traj_mix_component_path")
			if path_has_records(traj_train_path):
				train_target = {
					"label": "trajectory_train_fit",
					"path": traj_train_path,
					"metric_mode": "trajectory",
					"max_samples": resolve_max_samples(config.train_generation_eval_max_samples),
					"generation_max_new_tokens": generation_max_new_tokens,
				}
		append_target(train_target)

	if config.task_name == "coc":
		append_target(
			{
				"label": "eval_coc",
				"path": prepared_paths["eval_split_path"],
				"metric_mode": "planning",
				"max_samples": resolve_max_samples(config.max_evaluation_examples),
				"generation_max_new_tokens": generation_max_new_tokens,
			}
		)
	elif config.task_name in {"traj", "trajectory"}:
		append_target(
			{
				"label": "task_eval",
				"path": prepared_paths["eval_split_path"],
				"metric_mode": "trajectory",
				"max_samples": resolve_max_samples(config.max_evaluation_examples),
				"generation_max_new_tokens": generation_max_new_tokens,
			}
		)

	trajectory_eval_path = prepared_paths.get("trajectory_eval_path")
	if path_has_records(trajectory_eval_path):
		if config.task_name == "coc":
			label = "eval_traj"
		else:
			label = "trajectory_transfer" if config.task_name == "vqa" else "navsim_transfer"
		append_target(
			{
				"label": label,
				"path": trajectory_eval_path,
				"metric_mode": "trajectory",
				"max_samples": resolve_max_samples(config.trajectory_eval_max_samples),
				"generation_max_new_tokens": generation_max_new_tokens,
			}
		)
	return targets


def get_named_eval_targets(
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
) -> List[Dict[str, Any]]:
	if config.task_name != "coc":
		return []

	targets: List[Dict[str, Any]] = []
	main_eval_path = prepared_paths.get("swift_eval_path")
	if path_has_records(main_eval_path):
		targets.append(
			{
				"label": "eval_coc",
				"path": main_eval_path,
				"source_metric_prefix": "eval",
				"record_count": count_jsonl_records(main_eval_path),
			}
		)

	trajectory_eval_swift_path = prepared_paths.get("trajectory_eval_swift_path")
	if path_has_records(trajectory_eval_swift_path):
		targets.append(
			{
				"label": "eval_traj",
				"path": trajectory_eval_swift_path,
				"source_metric_prefix": "eval_traj",
				"record_count": count_jsonl_records(trajectory_eval_swift_path),
			}
		)
	return targets


def rename_metric_prefix(
	metrics: Dict[str, Any],
	source_prefix: str,
	target_prefix: str,
) -> Dict[str, Any]:
	source_token = f"{source_prefix}_"
	target_token = f"{target_prefix}_"
	renamed: Dict[str, Any] = {}
	for key, value in metrics.items():
		if key.startswith(source_token):
			renamed[f"{target_token}{key[len(source_token):]}"] = value
		elif source_prefix != "eval" and key.startswith("eval_"):
			renamed[f"{target_token}{key[len('eval_'):]}"] = value
		else:
			renamed[key] = value
	return renamed


def extract_metric_group(metrics: Dict[str, Any], prefix: str) -> Dict[str, Any]:
	prefix_token = f"{prefix}_"
	return {
		key[len(prefix_token):]: value
		for key, value in metrics.items()
		if key.startswith(prefix_token)
	}


def build_named_eval_payload(
	label: str,
	dataset_path: Path,
	global_step: int,
	run_name: str,
	metrics: Dict[str, Any],
	record_count: Optional[int] = None,
) -> Dict[str, Any]:
	payload = {
		"evaluation_label": label,
		"global_step": global_step,
		"run_name": run_name,
		"eval_dataset_path": str(dataset_path),
	}
	if record_count is not None:
		payload["eval_record_count"] = int(record_count)
	payload.update(format_numeric_metrics(metrics))
	return payload


def persist_named_eval_result(
	output_dir: Path,
	label: str,
	global_step: int,
	payload: Dict[str, Any],
) -> Path:
	evaluation_dir = output_dir / "evaluation"
	step_dir = evaluation_dir / f"step_{global_step}"
	metrics_path = step_dir / f"{label}_metrics.json"
	result = dict(payload)
	result["metrics_path"] = str(metrics_path)
	write_json(metrics_path, result)
	write_json(evaluation_dir / f"latest_{label}_metrics.json", result)
	append_jsonl_record(evaluation_dir / "named_evaluation_metrics.jsonl", result)
	return metrics_path


def log_named_eval_result_to_wandb(
	label: str,
	global_step: int,
	metrics: Dict[str, Any],
) -> None:
	grouped_metrics = extract_metric_group(metrics, label)
	if not grouped_metrics:
		return
	log_wandb_metrics(build_wandb_metric_namespace_payload("evaluation", label, grouped_metrics), step=global_step)


def build_swift_dataset_kwargs_from_args(args) -> Dict[str, Any]:
	if hasattr(args, "get_dataset_kwargs"):
		dataset_kwargs = args.get_dataset_kwargs()
		return dict(dataset_kwargs) if dataset_kwargs is not None else {}

	return {
		"seed": getattr(args, "data_seed", getattr(args, "seed", 42)),
		"num_proc": getattr(args, "dataset_num_proc", 1),
		"load_from_cache_file": getattr(args, "load_from_cache_file", True),
		"streaming": getattr(args, "streaming", False),
		"interleave_prob": getattr(args, "interleave_prob", None),
		"stopping_strategy": getattr(args, "stopping_strategy", "first_exhausted"),
		"shuffle_buffer_size": getattr(args, "shuffle_buffer_size", 1000),
		"use_hf": getattr(args, "use_hf", None),
		"hub_token": getattr(args, "hub_token", None),
		"download_mode": getattr(args, "download_mode", "reuse_dataset_if_exists"),
		"columns": getattr(args, "columns", None),
		"strict": getattr(args, "strict", False),
		"model_name": getattr(args, "model_name", None),
		"model_author": getattr(args, "model_author", None),
		"remove_unused_columns": getattr(args, "remove_unused_columns", True),
	}


def load_swift_eval_dataset_for_trainer(trainer, dataset_path: Path):
	from swift.dataset import (
		AddLengthPreprocessor,
		EncodePreprocessor,
		IterablePackingDataset,
		LazyLLMDataset,
		PackingDataset,
		load_dataset as swift_load_dataset,
	)

	args = trainer.args
	template = trainer.template
	dataset_kwargs = build_swift_dataset_kwargs_from_args(args)
	dataset_kwargs.pop("interleave_prob", None)
	val_dataset_shuffle = getattr(args, "val_dataset_shuffle", False)
	lazy_tokenize = getattr(args, "lazy_tokenize", False)
	streaming = getattr(args, "streaming", False)
	truncation_strategy = getattr(args, "truncation_strategy", "delete")
	dataset_num_proc = getattr(args, "dataset_num_proc", 1)
	load_from_cache_file = getattr(args, "load_from_cache_file", True)
	strict = getattr(args, "strict", False)
	data_seed = getattr(args, "data_seed", getattr(args, "seed", 42))
	packing = getattr(args, "packing", False)
	packing_length = getattr(args, "packing_length", None)
	packing_num_proc = getattr(args, "packing_num_proc", 1)
	_, eval_dataset = swift_load_dataset(
		[str(dataset_path)],
		split_dataset_ratio=1.0,
		shuffle=val_dataset_shuffle,
		**dataset_kwargs,
	)
	if eval_dataset is None:
		raise ValueError(f"Failed to load evaluation dataset from {dataset_path}")

	if not lazy_tokenize and not streaming:
		preprocessor_cls = EncodePreprocessor if truncation_strategy == "split" else AddLengthPreprocessor
		preprocessor = preprocessor_cls(template=template)
		model_meta = getattr(args, "model_meta", None)
		is_multimodal = bool(getattr(model_meta, "is_multimodal", False))
		batch_size = 100 if is_multimodal else 1000
		eval_dataset = preprocessor(
			eval_dataset,
			num_proc=dataset_num_proc,
			load_from_cache_file=load_from_cache_file,
			strict=strict,
			batch_size=batch_size,
		)
		if hasattr(eval_dataset, "__len__") and len(eval_dataset) == 0:
			raise ValueError(f"Evaluation dataset is empty after preprocessing: {dataset_path}")

	if not streaming and truncation_strategy != "split":
		eval_dataset = LazyLLMDataset(
			eval_dataset,
			template.encode,
			strict=strict,
			random_state=data_seed,
		)

	if packing:
		packing_dataset_cls = IterablePackingDataset if streaming else PackingDataset
		eval_dataset = packing_dataset_cls(
			template,
			eval_dataset,
			num_proc=dataset_num_proc,
			packing_length=packing_length,
			packing_num_proc=packing_num_proc,
			strict=strict,
			load_from_cache_file=load_from_cache_file,
		)
	elif streaming:
		preprocessor = EncodePreprocessor(template=template)
		eval_dataset = preprocessor(
			eval_dataset,
			num_proc=dataset_num_proc,
			load_from_cache_file=load_from_cache_file,
			strict=strict,
		)

	return eval_dataset


def evaluate_generation_metrics(
	generation_rows: List[Dict[str, Any]],
	metric_mode: str,
	expected_waypoint_count: int,
) -> Dict[str, Any]:
	if metric_mode == "planning":
		predictions = [str(row.get("generated_answer", "")) for row in generation_rows]
		references = [str(row.get("reference_answer", "")) for row in generation_rows]
		return format_metrics(
			evaluate_prediction_pairs(
				predictions,
				references,
				expected_waypoint_count=expected_waypoint_count,
			)
		)
	return format_numeric_metrics(summarize_trajectory_metrics(generation_rows, expected_waypoint_count))


def unwrap_generation_model(model):
	current = model
	visited: set[int] = set()
	while current is not None and id(current) not in visited:
		visited.add(id(current))
		next_model = getattr(current, "module", None)
		if next_model is None or not hasattr(next_model, "generate"):
			break
		current = next_model
	return current


def get_generation_eval_model(model, accelerator=None):
	if accelerator is not None:
		try:
			unwrapped_model = accelerator.unwrap_model(model)
		except Exception:
			unwrapped_model = None
		if unwrapped_model is not None and hasattr(unwrapped_model, "generate"):
			return unwrapped_model
	return unwrap_generation_model(model)


def _iter_zero3_offload_parameters(module):
	for _, parameter in module.named_parameters(recurse=True):
		yield parameter
	external_parameters_getter = getattr(module, "ds_external_parameters", None)
	if callable(external_parameters_getter):
		for _, parameter in external_parameters_getter():
			yield parameter


def _get_zero3_parameter_offload(model):
	optimizer = getattr(model, "optimizer", None)
	if optimizer is None:
		return None
	parameter_offload = getattr(optimizer, "parameter_offload", None)
	if parameter_offload is not None:
		return parameter_offload
	return optimizer


def _remove_zero3_generation_hooks(model):
	optimizer_offload = _get_zero3_parameter_offload(model)
	if optimizer_offload is None:
		return None
	module = getattr(optimizer_offload, "module", None)
	if module is None:
		return None
	for parameter in _iter_zero3_offload_parameters(module):
		active_sub_modules = getattr(parameter, "ds_active_sub_modules", None)
		if hasattr(active_sub_modules, "clear"):
			active_sub_modules.clear()
	for hook in list(getattr(optimizer_offload, "forward_hooks", [])):
		hook.remove()
	for hook in list(getattr(optimizer_offload, "backward_hooks", [])):
		hook.remove()
	optimizer_offload.forward_hooks = []
	optimizer_offload.backward_hooks = []
	return optimizer_offload


def _restore_zero3_generation_hooks(optimizer_offload):
	if optimizer_offload is None:
		return
	import deepspeed

	if Version(deepspeed.__version__) >= Version("0.16.4"):
		optimizer_offload._register_deepspeed_module(optimizer_offload.module)
	else:
		optimizer_offload._register_hooks_recursively(optimizer_offload.module)


@contextmanager
def unwrap_generation_model_for_step_eval(model, accelerator, gather_deepspeed3_params=True):
	unwrapped_model = get_generation_eval_model(model, accelerator)
	if accelerator is None:
		yield unwrapped_model
		return
	if swift_unwrap_model_for_generation is not None:
		try:
			with swift_unwrap_model_for_generation(
				model,
				accelerator,
				gather_deepspeed3_params=gather_deepspeed3_params,
			) as swift_eval_model:
				yield swift_eval_model
			return
		except ModuleNotFoundError as exc:
			if exc.name != "trl":
				raise
	deepspeed_plugin = getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None)
	if (
		deepspeed_plugin is None
		or getattr(deepspeed_plugin, "zero_stage", None) != 3
		or not gather_deepspeed3_params
	):
		yield unwrapped_model
		return
	import deepspeed

	parameters = [parameter for _, parameter in model.named_parameters()]
	optimizer_offload = _remove_zero3_generation_hooks(model)
	try:
		with deepspeed.zero.GatheredParameters(parameters):
			yield unwrapped_model
	finally:
		_restore_zero3_generation_hooks(optimizer_offload)


def get_model_device(model) -> torch.device:
	for parameter in model.parameters():
		return parameter.device
	return torch.device("cpu")


def run_generation_eval_target(
	model,
	processor,
	config: TrainConfig,
	run_name: str,
	target: Dict[str, Any],
	global_step: int,
	generation_template: Optional[Any] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
	eval_path = Path(target["path"])
	eval_records = read_jsonl(eval_path)
	max_samples = int(target.get("max_samples") or 0)
	selection_seed = compute_generation_sample_seed(config.seed, str(target["label"]), global_step)
	eval_records, selection_metadata = select_generation_eval_records(
		records=eval_records,
		max_samples=max_samples,
		seed=selection_seed,
	)
	if not eval_records:
		raise ValueError(f"No evaluation samples available for {target['label']}: {eval_path}")
	generation_max_new_tokens = int(target.get("generation_max_new_tokens") or config.generation_max_new_tokens)

	device = get_model_device(model)
	metric_mode = str(target["metric_mode"])
	label = str(target["label"])
	start_time = time.time()
	generation_rows: List[Dict[str, Any]] = []
	for sample in eval_records:
		generation_result = generate_sample_answer(
			model=model,
			processor=processor,
			sample=sample,
			device=device,
			metric_mode=metric_mode,
			expected_waypoint_count=config.waypoint_count,
			max_new_tokens=generation_max_new_tokens,
			generation_template=generation_template,
		)
		human_prompt = generation_result["human_prompt"]
		reference = generation_result["reference_answer"]
		generated_answer = generation_result["generated_answer"]
		generated_token_count = generation_result["generated_token_count"]
		error = generation_result["error"]

		raw_prediction_points = extract_relaxed_trajectory_points(generated_answer)
		raw_reference_points = extract_relaxed_trajectory_points(reference)
		prediction_points = normalize_trajectory_points(raw_prediction_points, config.waypoint_count)
		reference_points = normalize_trajectory_points(raw_reference_points, config.waypoint_count)
		ade = average_displacement_error(prediction_points, reference_points)
		fde = final_displacement_error(prediction_points, reference_points)
		parsed_prediction = parse_planning_output(generated_answer)
		parsed_reference = parse_planning_output(reference)

		row = {
			"id": sample.get("id"),
			"global_step": global_step,
			"run_name": run_name,
			"evaluation_label": label,
			"evaluation_mode": metric_mode,
			"human_prompt": human_prompt,
			"reference_answer": reference,
			"generated_answer": generated_answer,
			"generated_token_count": generated_token_count,
			"generation_attempt": generation_result["generation_attempt"],
			"assistant_prefix_used": generation_result["assistant_prefix_used"],
			"image": sample.get("image"),
			"video": sample.get("video"),
			"prediction_waypoint_count": len(raw_prediction_points),
			"reference_waypoint_count": len(raw_reference_points),
			"prediction_format_valid": bool(parsed_prediction.get("is_valid")) if metric_mode == "planning" else len(prediction_points) == config.waypoint_count,
			"reference_format_valid": bool(parsed_reference.get("is_valid")) if metric_mode == "planning" else len(reference_points) == config.waypoint_count,
			"ade": float(ade) if ade is not None else None,
			"fde": float(fde) if fde is not None else None,
		}
		if metric_mode == "planning":
			row["prediction_coc"] = str(parsed_prediction.get("coc", ""))
			row["reference_coc"] = str(parsed_reference.get("coc", ""))
		if error is not None:
			row["error"] = error
		generation_rows.append(row)

	metrics = evaluate_generation_metrics(
		generation_rows=generation_rows,
		metric_mode=metric_mode,
		expected_waypoint_count=config.waypoint_count,
	)
	elapsed_seconds = time.time() - start_time
	metrics.update(
		{
			"run_name": run_name,
			"evaluation_label": label,
			"evaluation_mode": metric_mode,
			"global_step": global_step,
			"eval_jsonl_path": str(eval_path),
			"generated_examples": len(generation_rows),
			"generation_runtime_seconds": round(elapsed_seconds, 6),
			"generation_seconds_per_sample": round(elapsed_seconds / len(generation_rows), 6) if generation_rows else 0.0,
		}
	)
	metrics.update(selection_metadata)
	return format_numeric_metrics(metrics), generation_rows


def persist_generation_eval_result(
	output_dir: Path,
	label: str,
	global_step: int,
	metrics: Dict[str, Any],
	generation_rows: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
	evaluation_dir = output_dir / "evaluation"
	step_dir = evaluation_dir / f"step_{global_step}"
	metrics_path = step_dir / f"{label}_metrics.json"
	generations_path = step_dir / f"{label}_generations.jsonl"
	existing_payload = read_json_if_exists(metrics_path) or {}
	payload = dict(existing_payload)
	payload.update(metrics)
	payload["metrics_path"] = str(metrics_path)
	payload["generations_path"] = str(generations_path)
	write_json(metrics_path, payload)
	write_jsonl(generations_path, generation_rows)
	write_json(evaluation_dir / f"latest_{label}_metrics.json", payload)
	write_jsonl(evaluation_dir / f"latest_{label}_generations.jsonl", generation_rows)
	append_jsonl_record(evaluation_dir / "generation_evaluation_metrics.jsonl", payload)
	return metrics_path, generations_path


def log_generation_eval_result_to_wandb(
	label: str,
	global_step: int,
	metrics: Dict[str, Any],
	generation_rows: List[Dict[str, Any]],
	limit: int,
	mirror_to_evaluation_namespace: bool = False,
) -> None:
	run = get_active_wandb_run()
	if run is None:
		return
	ensure_wandb_metric_definitions(run)
	log_wandb_metrics(build_wandb_metric_namespace_payload("generation_eval", label, metrics), step=global_step)
	if mirror_to_evaluation_namespace:
		log_wandb_metrics(build_wandb_metric_namespace_payload("evaluation", label, metrics), step=global_step)
	table = build_wandb_prediction_table(label, generation_rows, limit=limit)
	if table is not None:
		run.log({
			WANDB_GLOBAL_STEP_METRIC: int(global_step),
			f"generation_eval/{label}/predictions": table,
		})


class StepGenerationEvalCallback(TrainerCallback):
	def __init__(
		self,
		trainer,
		config: TrainConfig,
		prepared_paths: Dict[str, Path],
		run_name: str,
	):
		self.trainer = trainer
		self.config = config
		self.prepared_paths = prepared_paths
		self.run_name = run_name
		self.targets = get_generation_eval_targets(config, prepared_paths, online=True)
		self.named_eval_targets = get_named_eval_targets(config, prepared_paths)
		self.named_eval_dataset_cache: Dict[str, Any] = {}
		self.active_named_eval_target: Optional[Dict[str, Any]] = None
		self.last_logged_step = -1
		self.enabled = bool(self.targets)
		self.is_write_rank = is_rank_zero()
		self.processor = None
		if self.enabled:
			self.processor = AutoProcessor.from_pretrained(
				config.model_path,
				trust_remote_code=True,
				padding_side="right",
				use_fast=False,
			)

	def _get_named_eval_dataset(self, target: Dict[str, Any]):
		label = str(target["label"])
		cached = self.named_eval_dataset_cache.get(label)
		if cached is not None:
			return cached
		dataset = load_swift_eval_dataset_for_trainer(self.trainer, Path(target["path"]))
		self.named_eval_dataset_cache[label] = dataset
		return dataset

	def _persist_named_eval_metrics(self, target: Dict[str, Any], global_step: int, metrics: Dict[str, Any]) -> None:
		if not self.is_write_rank:
			return
		label = str(target["label"])
		renamed_metrics = rename_metric_prefix(
			metrics,
			source_prefix=str(target.get("source_metric_prefix") or label),
			target_prefix=label,
		)
		payload = build_named_eval_payload(
			label=label,
			dataset_path=Path(target["path"]),
			global_step=global_step,
			run_name=self.run_name,
			metrics=renamed_metrics,
			record_count=target.get("record_count"),
		)
		metrics_path = persist_named_eval_result(
			output_dir=Path(self.trainer.args.output_dir),
			label=label,
			global_step=global_step,
			payload=payload,
		)
		log_named_eval_result_to_wandb(label=label, global_step=global_step, metrics=renamed_metrics)
		print(
			f"=== 命名评估结果已保存: step={global_step}, label={label}, "
			f"records={target.get('record_count')}, metrics={metrics_path} ==="
		)

	def on_evaluate(self, args, state, control, model=None, **kwargs):
		metrics = kwargs.get("metrics")
		if self.active_named_eval_target is not None:
			if isinstance(metrics, dict):
				self._persist_named_eval_metrics(self.active_named_eval_target, state.global_step, metrics)
			return control

		if (not self.targets and not self.named_eval_targets) or state.global_step <= 0:
			return control
		if state.global_step == self.last_logged_step:
			return control

		if self.named_eval_targets and isinstance(metrics, dict):
			self._persist_named_eval_metrics(self.named_eval_targets[0], state.global_step, metrics)

		for target in self.named_eval_targets[1:]:
			if self.is_write_rank:
				print(
					f"=== 开始附加评估: step={state.global_step}, label={target['label']}, "
					f"dataset={target['path']} ==="
				)
			self.active_named_eval_target = target
			try:
				aux_metrics = self.trainer.evaluate(
					eval_dataset=self._get_named_eval_dataset(target),
					metric_key_prefix=str(target["label"]),
				)
			finally:
				self.active_named_eval_target = None
			if self.is_write_rank:
				print(
					f"=== 附加评估完成: step={state.global_step}, label={target['label']}, "
					f"loss={aux_metrics.get(str(target['label']) + '_loss')} ==="
				)

		distributed_barrier_if_initialized()
		if not self.enabled or self.processor is None:
			self.last_logged_step = state.global_step
			distributed_barrier_if_initialized()
			return control

		model_for_mode = model or kwargs.get("model") or getattr(self.trainer, "model", None)
		if model_for_mode is None:
			self.last_logged_step = state.global_step
			distributed_barrier_if_initialized()
			return control
		wrapped_generation_model = getattr(self.trainer, "model_wrapped", None) or model_for_mode
		accelerator = getattr(self.trainer, "accelerator", None)
		fallback_eval_model = get_generation_eval_model(wrapped_generation_model, accelerator)
		if fallback_eval_model is None or not hasattr(fallback_eval_model, "generate"):
			print(f"=== 跳过 step generation eval: global_step={state.global_step}, model.generate 不可用 ===")
			self.last_logged_step = state.global_step
			distributed_barrier_if_initialized()
			return control
		generation_template = getattr(self.trainer, "template", None)
		gather_deepspeed3_params = bool(getattr(args, "ds3_gather_for_generation", True))
		using_generation_unwrap_context = accelerator is not None
		unwrap_context = unwrap_generation_model_for_step_eval(
			wrapped_generation_model,
			accelerator,
			gather_deepspeed3_params=gather_deepspeed3_params,
		)
		template_context = (
			generation_template.generate_context()
			if generation_template is not None and hasattr(generation_template, "generate_context") else nullcontext()
		)

		wrapped_was_training = bool(getattr(wrapped_generation_model, "training", False))
		model_was_training = bool(getattr(model_for_mode, "training", False))
		try:
			if self.is_write_rank:
				print(
					f"=== 开始 step generation eval: step={state.global_step}, targets={len(self.targets)}, "
					f"sample_cap={self.config.step_generation_max_samples}, "
					f"max_new_tokens={self.config.step_generation_max_new_tokens} ==="
				)
				print(
					f"=== step generation runtime model: model={type(model_for_mode).__name__}, "
					f"wrapped={type(wrapped_generation_model).__name__}, "
					f"fallback_eval={type(fallback_eval_model).__name__}, "
					f"unwrap_context={using_generation_unwrap_context}, "
					f"ds3_gather={gather_deepspeed3_params}, "
					f"template_context={generation_template is not None and hasattr(generation_template, 'generate_context')} ==="
				)
			wrapped_generation_model.eval()
			model_for_mode.eval()
			gc.collect()
			empty_device_cache()
			with unwrap_context as eval_model, template_context:
				for target in self.targets:
					try:
						metrics, generation_rows = run_generation_eval_target(
							model=eval_model,
							processor=self.processor,
							config=self.config,
							run_name=self.run_name,
							target=target,
							global_step=state.global_step,
							generation_template=generation_template,
						)
						if self.is_write_rank:
							metrics_path, generations_path = persist_generation_eval_result(
								output_dir=Path(args.output_dir),
								label=str(target["label"]),
								global_step=state.global_step,
								metrics=metrics,
								generation_rows=generation_rows,
							)
							metrics["metrics_path"] = str(metrics_path)
							metrics["generations_path"] = str(generations_path)
							log_generation_eval_result_to_wandb(
								label=str(target["label"]),
								global_step=state.global_step,
								metrics=metrics,
								generation_rows=generation_rows,
								limit=self.config.wandb_prediction_table_rows,
								mirror_to_evaluation_namespace=bool(self.named_eval_targets),
							)
							print(
								f"=== step generation eval 完成: step={state.global_step}, label={target['label']}, "
								f"samples={metrics.get('generated_examples')}, ade={metrics.get('trajectory_ade')}, "
								f"fde={metrics.get('trajectory_fde')} ==="
							)
					except Exception as exc:
						if self.is_write_rank:
							print(
								f"=== step generation eval 失败: step={state.global_step}, "
								f"label={target['label']}, error={exc} ==="
							)
		finally:
			gc.collect()
			empty_device_cache()
			if wrapped_was_training:
				wrapped_generation_model.train()
			if model_was_training:
				model_for_mode.train()
			distributed_barrier_if_initialized()

		self.last_logged_step = state.global_step
		return control


def patch_step_generation_eval_callback(
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
	run_name: str,
) -> None:
	from swift.trainers.mixin import SwiftMixin

	SwiftMixin._qwen_step_generation_eval_state = {
		"config": config,
		"prepared_paths": prepared_paths,
		"run_name": run_name,
	}
	if hasattr(SwiftMixin, "_qwen_local_original_add_callbacks"):
		return

	SwiftMixin._qwen_local_original_add_callbacks = SwiftMixin._add_callbacks

	def _add_callbacks(self):
		SwiftMixin._qwen_local_original_add_callbacks(self)
		state = getattr(SwiftMixin, "_qwen_step_generation_eval_state", None)
		if not state:
			return
		if any(isinstance(callback, StepGenerationEvalCallback) for callback in self.callback_handler.callbacks):
			return
		self.add_callback(
			StepGenerationEvalCallback(
				trainer=self,
				config=state["config"],
				prepared_paths=state["prepared_paths"],
				run_name=state["run_name"],
			)
		)

	SwiftMixin._add_callbacks = _add_callbacks


def export_trajectory_evaluations(
	config: TrainConfig,
	run_name: str,
	prepared_paths: Dict[str, Path],
	summary_row: Optional[Dict[str, Any]],
) -> None:
	if not is_rank_zero():
		return

	targets = [
		target for target in get_generation_eval_targets(config, prepared_paths, online=False) if Path(target["path"]).exists()
	]
	if not targets:
		return

	online_targets = [
		target for target in get_generation_eval_targets(config, prepared_paths, online=True)
		if Path(target["path"]).exists()
	]
	if has_saved_online_generation_results(Path(config.output_dir), online_targets):
		print(
			"=== 跳过训练后 checkpoint 重载轨迹导出：已存在训练阶段 generation 结果；"
			"如需强制重载导出，请设置 FORCE_POST_TRAIN_EXPORT_RELOAD=true ==="
		)
		return

	checkpoint_path = load_generation_checkpoint(summary_row, Path(config.output_dir))
	if checkpoint_path is None:
		print("=== 跳过轨迹评测导出：未找到可用 checkpoint ===")
		return

	gc.collect()
	empty_device_cache()
	device = get_generation_device()
	processor = AutoProcessor.from_pretrained(
		config.model_path,
		trust_remote_code=True,
		padding_side="right",
		use_fast=False,
	)
	model = load_generation_model_for_export(config, checkpoint_path)
	model.to(device)
	model.eval()

	evaluation_dir = Path(config.output_dir) / "evaluation"
	for target in targets:
		metrics, generation_rows = run_generation_eval_target(
			model=model,
			processor=processor,
			config=config,
			run_name=run_name,
			target=target,
			global_step=0,
		)
		metrics["checkpoint_path"] = str(checkpoint_path)
		label = str(target["label"])
		metrics_path = evaluation_dir / f"{label}_trajectory_metrics.json"
		generations_path = evaluation_dir / f"{label}_trajectory_generations.jsonl"
		write_json(metrics_path, metrics)
		write_jsonl(generations_path, generation_rows)
		print(
			f"=== 轨迹评测结果已导出: label={label}, metrics={metrics_path}, generations={generations_path} ==="
		)

	del model
	gc.collect()
	empty_device_cache()


def export_evaluation_results(config: TrainConfig, run_name: str) -> None:
	if not is_rank_zero():
		return

	logging_path = Path(config.output_dir) / "logging.jsonl"
	if not logging_path.exists() or logging_path.stat().st_size == 0:
		print(f"=== 跳过评估结果导出：未找到日志文件 {logging_path} ===")
		return

	log_history, summary_row = load_log_history_rows(logging_path)
	eval_records = [record for record in log_history if is_eval_record(record)]
	evaluation_dir = Path(config.output_dir) / "evaluation"
	evaluation_rows: List[Dict[str, Any]] = []

	for index, record in enumerate(eval_records, start=1):
		step = parse_global_step(record) or 0
		evaluation_name = f"eval_{index:04d}_step_{step}"
		payload = {
			"evaluation_name": evaluation_name,
			"global_step": step,
			"run_name": run_name,
		}
		payload.update(record)
		write_json(evaluation_dir / f"{evaluation_name}_metrics.json", payload)
		evaluation_rows.append(payload)

	if evaluation_rows:
		write_jsonl(evaluation_dir / "evaluation_metrics.jsonl", evaluation_rows)
		write_json(evaluation_dir / "latest_evaluation_metrics.json", evaluation_rows[-1])

	train_record = next((record for record in reversed(log_history) if "train_loss" in record), None)
	training_summary: Dict[str, Any] = {
		"run_name": run_name,
		"output_dir": config.output_dir,
		"num_evaluations": len(evaluation_rows),
	}
	if train_record is not None:
		training_summary["train_metrics"] = train_record
	if evaluation_rows:
		training_summary["latest_evaluation_metrics"] = evaluation_rows[-1]
	if summary_row is not None:
		for key in ["best_metric", "best_model_checkpoint", "last_model_checkpoint", "global_step", "memory"]:
			if key in summary_row:
				training_summary[key] = summary_row[key]
	prepared_paths = get_output_paths(config)
	try:
		export_generation_results(config, run_name, prepared_paths, summary_row, evaluation_rows)
		export_trajectory_evaluations(config, run_name, prepared_paths, summary_row)
	except Exception as exc:
		training_summary["generation_export_error"] = str(exc)
		print(f"=== 评测导出失败，已跳过: {exc} ===")
	if evaluation_rows:
		write_jsonl(evaluation_dir / "evaluation_metrics.jsonl", evaluation_rows)
		write_json(evaluation_dir / "latest_evaluation_metrics.json", evaluation_rows[-1])
	if evaluation_rows and "generated_examples" in evaluation_rows[-1]:
		training_summary["latest_evaluation_metrics"] = evaluation_rows[-1]
	write_json(evaluation_dir / "training_summary.json", training_summary)

	print(
		f"=== 评估结果已导出: dir={evaluation_dir}, eval_count={len(evaluation_rows)}, "
		f"latest={evaluation_dir / 'latest_evaluation_metrics.json'} ==="
	)


def stringify_bool(value: bool) -> str:
	return "true" if value else "false"


def build_run_name(config: TrainConfig) -> str:
	dataset_name = Path(config.train_jsonl_path).stem
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	lr_str = f"{config.learning_rate:.0e}".replace("+", "")
	return (
		f"qwen2_5vl_sft_{dataset_name}_bs{config.per_device_train_batch_size}"
		f"_ep{config.epochs}_lr{lr_str}_{timestamp}"
	)


def parse_checkpoint_step(path: Path) -> int:
	match = re.search(r"checkpoint-(\d+)$", path.name)
	if match is None:
		return -1
	return int(match.group(1))


def find_latest_checkpoint(output_dir: Path) -> Optional[Path]:
	checkpoints = sorted(
		(path for path in output_dir.glob("checkpoint-*") if path.is_dir()),
		key=parse_checkpoint_step,
	)
	if not checkpoints:
		return None
	return checkpoints[-1]


def load_previous_training_args(output_dir: Path) -> Dict[str, Any]:
	args_path = output_dir / "args.json"
	if not args_path.is_file():
		return {}
	try:
		with args_path.open("r", encoding="utf-8") as handle:
			payload = json.load(handle)
	except (OSError, json.JSONDecodeError):
		return {}
	if not isinstance(payload, dict):
		return {}
	return payload


def sync_resume_trainer_state(config: TrainConfig) -> None:
	if not config.resume_from_checkpoint:
		return

	trainer_state_path = Path(config.resume_from_checkpoint) / "trainer_state.json"
	if not trainer_state_path.is_file():
		return

	try:
		with trainer_state_path.open("r", encoding="utf-8") as handle:
			payload = json.load(handle)
	except (OSError, json.JSONDecodeError):
		return

	if not isinstance(payload, dict):
		return

	target_values = {
		"logging_steps": int(config.logging_steps),
		"eval_steps": int(config.eval_steps),
		"save_steps": int(config.save_steps),
	}
	if config.max_steps > 0:
		target_values["max_steps"] = int(config.max_steps)
	changed_keys: List[str] = []
	for key, value in target_values.items():
		current_value = payload.get(key)
		if current_value == value:
			continue
		payload[key] = value
		changed_keys.append(f"{key}={current_value}->{value}")

	if not changed_keys:
		return

	write_json(trainer_state_path, payload)
	if is_rank_zero():
		print(
			f"=== 已同步恢复状态: checkpoint={config.resume_from_checkpoint}, "
			f"changes={', '.join(changed_keys)} ==="
		)


def read_text_if_exists(path: Path) -> str:
	if not path.is_file():
		return ""
	try:
		return path.read_text(encoding="utf-8")
	except OSError:
		return ""


def extract_wandb_run_id(run_dir: Path) -> Optional[str]:
	match = re.search(r"(?:offline-)?run-\d{8}_\d{6}-([A-Za-z0-9]+)$", run_dir.name)
	if match is None:
		return None
	return match.group(1)


def iter_wandb_run_dirs(wandb_root: Path) -> List[Path]:
	if not wandb_root.is_dir():
		return []

	ordered_dirs: List[Path] = []
	latest_run = wandb_root / "latest-run"
	if latest_run.exists():
		ordered_dirs.append(latest_run.resolve())

	all_runs = [
		path
		for path in wandb_root.iterdir()
		if path.is_dir() and re.match(r"(?:offline-)?run-\d{8}_\d{6}-[A-Za-z0-9]+$", path.name)
	]
	all_runs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
	ordered_dirs.extend(all_runs)

	unique_dirs: List[Path] = []
	seen: set[str] = set()
	for path in ordered_dirs:
		resolved = str(path.resolve())
		if resolved in seen:
			continue
		seen.add(resolved)
		unique_dirs.append(path.resolve())
	return unique_dirs


def wandb_run_matches(run_dir: Path, output_dir: Path, run_name: str) -> bool:
	search_terms = [str(output_dir)]
	if run_name:
		search_terms.append(run_name)

	for relative_path in ["files/output.log", "files/config.yaml", "logs/debug.log"]:
		text = read_text_if_exists(run_dir / relative_path)
		if not text:
			continue
		if str(output_dir) in text and (not run_name or run_name in text):
			return True
		if run_name and run_name in text:
			return True
	return False


def detect_wandb_run_dir(wandb_root: Path, output_dir: Path, run_name: str) -> Optional[Path]:
	for run_dir in iter_wandb_run_dirs(wandb_root):
		if wandb_run_matches(run_dir, output_dir, run_name):
			return run_dir
	return None


def resolve_resume_from_checkpoint(config: TrainConfig) -> None:
	if config.resume_from_checkpoint:
		resolved_checkpoint = Path(resolve_optional_path(config.resume_from_checkpoint))
		if not resolved_checkpoint.exists():
			raise FileNotFoundError(f"Resume checkpoint does not exist: {resolved_checkpoint}")
		config.resume_from_checkpoint = str(resolved_checkpoint)
		sync_resume_trainer_state(config)
		return

	if not config.auto_resume:
		return

	latest_checkpoint = find_latest_checkpoint(Path(config.output_dir))
	if latest_checkpoint is not None:
		config.resume_from_checkpoint = str(latest_checkpoint.resolve())
		sync_resume_trainer_state(config)


def configure_wandb(config: TrainConfig) -> str:
	normalize_optional_env_var("WANDB_RUN_ID")
	normalize_optional_env_var("WANDB_RESUME")
	normalize_optional_env_var("WANDB_NAME")
	previous_args = load_previous_training_args(Path(config.output_dir))
	run_name = (
		os.environ.get("WANDB_NAME")
		or previous_args.get("run_name")
		or build_run_name(config)
	)
	wandb_dir = Path(os.environ.get("WANDB_DIR", Path(config.output_dir) / "wandb"))
	cache_dir = Path(os.environ.get("WANDB_CACHE_DIR", wandb_dir / ".cache"))
	wandb_dir.mkdir(parents=True, exist_ok=True)
	cache_dir.mkdir(parents=True, exist_ok=True)

	os.environ.setdefault("WANDB_MODE", "online")
	os.environ.setdefault("WANDB_PROJECT", "qwen2.5VL_SFT")
	os.environ["WANDB_NAME"] = run_name
	os.environ["WANDB_DIR"] = str(wandb_dir)
	os.environ["WANDB_CACHE_DIR"] = str(cache_dir)

	if config.resume_from_checkpoint:
		wandb_root = wandb_dir / "wandb"
		run_dir = detect_wandb_run_dir(wandb_root, Path(config.output_dir), run_name)
		wandb_run_id = os.environ.get("WANDB_RUN_ID") or config.wandb_run_id
		if not wandb_run_id and run_dir is not None:
			wandb_run_id = extract_wandb_run_id(run_dir)
		if wandb_run_id:
			os.environ["WANDB_RUN_ID"] = wandb_run_id
			os.environ["WANDB_RESUME"] = os.environ.get("WANDB_RESUME") or config.wandb_resume or "must"
	return run_name


def load_checkpoint_global_step(checkpoint_path: Optional[str]) -> int:
	if not checkpoint_path:
		return 0
	checkpoint = Path(checkpoint_path)
	trainer_state_path = checkpoint / "trainer_state.json"
	if trainer_state_path.is_file():
		try:
			with trainer_state_path.open("r", encoding="utf-8") as handle:
				payload = json.load(handle)
		except (OSError, json.JSONDecodeError):
			payload = None
		if isinstance(payload, dict):
			global_step = payload.get("global_step")
			if isinstance(global_step, (int, float)):
				return int(global_step)
	return max(0, parse_checkpoint_step(checkpoint))


def get_traj_warmup_marker_path(output_dir: str) -> Path:
	return Path(output_dir) / "phase_markers" / "traj_warmup_completed.json"


def should_run_training_phase(config: TrainConfig) -> bool:
	if config.max_steps <= 0:
		return True
	return load_checkpoint_global_step(config.resume_from_checkpoint) < config.max_steps


def finalize_wandb_phase() -> None:
	run = get_active_wandb_run()
	if run is None:
		return
	run_id = getattr(run, "id", None)
	if run_id:
		os.environ["WANDB_RUN_ID"] = str(run_id)
		os.environ["WANDB_RESUME"] = os.environ.get("WANDB_RESUME") or "must"
	try:
		run.finish()
	except Exception:
		return


def run_training_phase(
	sft_main,
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
	run_name: str,
	train_dataset_path: Optional[Path] = None,
	val_dataset_path: Optional[Path] = None,
) -> None:
	patch_step_generation_eval_callback(config, prepared_paths, run_name)
	resolved_train_dataset = train_dataset_path or prepared_paths["swift_train_path"]
	if val_dataset_path is not None:
		resolved_val_dataset = val_dataset_path
	elif use_trajectory_eval_as_validation(config, prepared_paths):
		resolved_val_dataset = prepared_paths["trajectory_eval_swift_path"]
	else:
		resolved_val_dataset = prepared_paths["swift_eval_path"]
	if is_rank_zero():
		train_records = count_jsonl_records(resolved_train_dataset) if resolved_train_dataset.exists() else 0
		val_records = count_jsonl_records(resolved_val_dataset) if resolved_val_dataset.exists() else 0
		print(
			f"=== 开始训练阶段: task={config.task_name}, model={config.model_path}, "
			f"train_dataset={resolved_train_dataset}, train_records={train_records}, "
			f"val_dataset={resolved_val_dataset}, val_records={val_records}, "
			f"resume={config.resume_from_checkpoint or 'none'} ==="
		)
	swift_args = build_swift_args(
		config,
		prepared_paths,
		run_name,
		train_dataset_path=train_dataset_path,
		val_dataset_path=val_dataset_path,
	)
	sft_main(swift_args)


def maybe_run_traj_warmup_phase(
	sft_main,
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
	run_name: str,
) -> TrainConfig:
	if config.train_traj_first_steps <= 0:
		return config

	marker_path = get_traj_warmup_marker_path(config.output_dir)
	if marker_path.is_file():
		next_config = copy.deepcopy(config)
		latest_checkpoint = find_latest_checkpoint(Path(config.output_dir))
		if latest_checkpoint is not None:
			next_config.resume_from_checkpoint = str(latest_checkpoint.resolve())
			sync_resume_trainer_state(next_config)
		if is_rank_zero():
			print(f"=== 检测到已完成的 traj warmup，直接进入 mixed training: marker={marker_path} ===")
		return next_config

	traj_train_path = prepared_paths.get("traj_mix_component_swift_train_path")
	if not path_has_records(traj_train_path):
		raise ValueError(
			"train_traj_first_steps > 0 requires a prepared trajectory mix component train split. "
			"Please provide MIX_TRAJ_SOURCE_PATH with mixing enabled."
		)

	traj_eval_path = prepared_paths.get("trajectory_eval_swift_path") or prepared_paths["swift_eval_path"]
	start_step = load_checkpoint_global_step(config.resume_from_checkpoint)
	warmup_target_step = start_step + int(config.train_traj_first_steps)
	if config.max_steps > 0:
		warmup_target_step = min(warmup_target_step, config.max_steps)
	if warmup_target_step <= start_step:
		if is_rank_zero():
			print(
				f"=== 跳过 traj warmup: start_step={start_step}, "
				f"target_step={warmup_target_step}, train_traj_first_steps={config.train_traj_first_steps} ==="
			)
		return config

	warmup_config = copy.deepcopy(config)
	warmup_config.max_steps = warmup_target_step
	warmup_config.save_steps = warmup_target_step
	if is_rank_zero():
		print(
			f"=== 开始 traj warmup: resume={warmup_config.resume_from_checkpoint}, "
			f"start_step={start_step}, target_step={warmup_target_step}, train_dataset={traj_train_path} ==="
		)
	run_training_phase(
		sft_main=sft_main,
		config=warmup_config,
		prepared_paths=prepared_paths,
		run_name=run_name,
		train_dataset_path=traj_train_path,
		val_dataset_path=traj_eval_path,
	)
	distributed_barrier_if_initialized()
	gc.collect()
	empty_device_cache()
	finalize_wandb_phase()

	latest_checkpoint = find_latest_checkpoint(Path(config.output_dir))
	if latest_checkpoint is None:
		raise FileNotFoundError(f"No checkpoint found after traj warmup under {config.output_dir}")
	write_json(
		marker_path,
		{
			"resume_from_checkpoint": str(config.resume_from_checkpoint or ""),
			"start_step": start_step,
			"target_step": warmup_target_step,
			"latest_checkpoint": str(latest_checkpoint.resolve()),
		},
	)

	next_config = copy.deepcopy(config)
	next_config.resume_from_checkpoint = str(latest_checkpoint.resolve())
	sync_resume_trainer_state(next_config)
	if is_rank_zero():
		print(f"=== traj warmup 完成，mixed training 将从 {next_config.resume_from_checkpoint} 继续 ===")
	return next_config


def patch_conv3d() -> None:
	if hasattr(nn.Conv3d, "_qwen_local_original_forward"):
		return

	nn.Conv3d._qwen_local_original_forward = nn.Conv3d.forward

	def forward(self, x):
		if any(stride != kernel for stride, kernel in zip(self.stride, self.kernel_size)):
			return self._qwen_local_original_forward(x)
		if any(padding != 0 for padding in self.padding):
			return self._qwen_local_original_forward(x)
		if any(dilation != 1 for dilation in self.dilation):
			return self._qwen_local_original_forward(x)
		if self.groups != 1:
			return self._qwen_local_original_forward(x)

		batch_size = x.shape[0]
		kernel_size = self.kernel_size
		x = x.unfold(2, kernel_size[0], kernel_size[0]).unfold(3, kernel_size[1], kernel_size[1]).unfold(
			4, kernel_size[2], kernel_size[2]
		)
		depth_out, height_out, width_out = x.shape[2:5]
		x = x.permute(0, 2, 3, 4, 1, 5, 6, 7).reshape(
			-1, self.in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2]
		)
		x = F.linear(x, self.weight.view(self.out_channels, -1), self.bias)
		x = x.view(batch_size, depth_out, height_out, width_out, self.out_channels).permute(0, 4, 1, 2, 3)
		return x

	nn.Conv3d.forward = forward


def patch_auto_processor_use_fast_false() -> None:
	if hasattr(AutoProcessor, "_qwen_local_original_from_pretrained"):
		return

	original = AutoProcessor.from_pretrained
	AutoProcessor._qwen_local_original_from_pretrained = original

	def from_pretrained(*args, **kwargs):
		kwargs["use_fast"] = False
		return original(*args, **kwargs)

	AutoProcessor.from_pretrained = from_pretrained


def _load_obs_bytes(path: str) -> bytes:
	if mox is None:
		raise RuntimeError("moxing is required to read obs:// media paths.")
	with mox.file.File(path, "rb") as handle:
		return handle.read()


def patch_obs_loaders() -> None:
	if hasattr(sys.modules.get(__name__), "_qwen_obs_patch_applied"):
		return

	try:
		from swift.template import vision_utils
	except ImportError:
		vision_utils = None

	if vision_utils is not None and not hasattr(vision_utils, "_qwen_local_original_load_file"):
		original_load_file = vision_utils.load_file
		vision_utils._qwen_local_original_load_file = original_load_file

		def load_file(path):
			if isinstance(path, str) and path.strip().startswith("obs://"):
				return BytesIO(_load_obs_bytes(path.strip()))
			return original_load_file(path)

		vision_utils.load_file = load_file

	try:
		import qwen_vl_utils
	except ImportError:
		qwen_vl_utils = None

	if qwen_vl_utils is not None and not hasattr(qwen_vl_utils, "_qwen_local_original_fetch_image"):
		original_fetch_image = qwen_vl_utils.fetch_image
		qwen_vl_utils._qwen_local_original_fetch_image = original_fetch_image

		def fetch_image(element, *args, **kwargs):
			image_path = None
			if isinstance(element, dict):
				image_path = element.get("image")
			elif isinstance(element, str):
				image_path = element
			if isinstance(image_path, str) and image_path.startswith("obs://"):
				image = Image.open(BytesIO(_load_obs_bytes(image_path)))
				image = ImageOps.exif_transpose(image)
				return image.convert("RGB")
			return original_fetch_image(element, *args, **kwargs)

		qwen_vl_utils.fetch_image = fetch_image

	globals()["_qwen_obs_patch_applied"] = True


def patch_qwen_rope_index() -> None:
	try:
		from swift.template.templates import qwen as swift_qwen_template
	except ImportError:
		return

	if hasattr(swift_qwen_template.Qwen2VLTemplate, "_qwen_local_original_get_position_ids"):
		return

	original_get_position_ids = swift_qwen_template.Qwen2VLTemplate._get_position_ids
	swift_qwen_template.Qwen2VLTemplate._qwen_local_original_get_position_ids = original_get_position_ids

	def _get_position_ids(self, inputs: Dict[str, Any]):
		base_model = self.get_base_model(self._get_model())
		if hasattr(base_model, "get_rope_index"):
			get_rope_index = base_model.get_rope_index
		else:
			get_rope_index = base_model.model.get_rope_index
		if hasattr(base_model, "config"):
			config = base_model.config
		else:
			config = base_model.model.config

		spatial_merge_size = getattr(getattr(config, "vision_config", None), "spatial_merge_size", 2)
		attention_mask = inputs.get("attention_mask_2d")
		if attention_mask is None:
			attention_mask = inputs.get("attention_mask")

		kwargs: Dict[str, Any] = {
			"spatial_merge_size": spatial_merge_size,
			"input_ids": inputs["input_ids"],
			"image_grid_thw": inputs.get("image_grid_thw"),
			"video_grid_thw": inputs.get("video_grid_thw"),
			"attention_mask": attention_mask,
		}
		if "mm_token_type_ids" in inspect.signature(get_rope_index).parameters:
			kwargs["mm_token_type_ids"] = self.create_mm_token_type_ids(inputs["input_ids"])
		elif not getattr(self, "is_training", False):
			return {}

		if self.version == "v2":
			position_ids, _ = get_rope_index_2(**kwargs)
		elif self.version == "v2_5":
			kwargs["second_per_grid_ts"] = inputs.get("second_per_grid_ts")
			position_ids, _ = get_rope_index_25(**kwargs)
		elif self.version == "v3":
			kwargs["second_per_grid_ts"] = inputs.get("second_per_grid_ts")
			position_ids, _ = get_rope_index_3(**kwargs)
		else:
			return original_get_position_ids(self, inputs)

		return {"position_ids": self._concat_text_position_ids(position_ids)}

	swift_qwen_template.Qwen2VLTemplate._get_position_ids = _get_position_ids


def apply_runtime_patches() -> None:
	patch_conv3d()
	patch_auto_processor_use_fast_false()
	patch_obs_loaders()
	patch_qwen_rope_index()


def get_output_paths(config: TrainConfig) -> Dict[str, Path]:
	output_dir = Path(config.output_dir)
	prepared_dir = output_dir / "swift_data"
	dataset_name = Path(config.train_jsonl_path).stem
	train_split_path = prepared_dir / f"{dataset_name}.train.jsonl"
	eval_split_path = prepared_dir / f"{dataset_name}.eval.jsonl"
	swift_train_path = prepared_dir / f"{dataset_name}.swift.train.jsonl"
	swift_eval_path = prepared_dir / f"{dataset_name}.swift.eval.jsonl"
	split_manifest_path = prepared_dir / f"{dataset_name}.split_manifest.json"
	component_train_split_path = train_split_path
	component_split_manifest_path = split_manifest_path
	vqa_mix_component_path: Optional[Path] = None
	traj_mix_component_path: Optional[Path] = None
	traj_mix_component_swift_train_path: Optional[Path] = None
	mix_manifest_path: Optional[Path] = None
	fsdp_config_path = prepared_dir / "swift_fsdp_config.json"
	mix_source_path = config.mix_traj_source_path or config.trajectory_eval_source_path
	if config.task_name == "vqa" and config.mixing_ratio and mix_source_path:
		component_train_split_path = prepared_dir / f"{dataset_name}.vqa_component.train.jsonl"
		train_split_path = prepared_dir / f"{dataset_name}.mixed.train.jsonl"
		swift_train_path = prepared_dir / f"{dataset_name}.mixed.swift.train.jsonl"
		component_split_manifest_path = prepared_dir / f"{dataset_name}.vqa_component.split_manifest.json"
		split_manifest_path = prepared_dir / f"{dataset_name}.mixed.split_manifest.json"
		vqa_mix_component_path = prepared_dir / f"{dataset_name}.mix_vqa_component.train.jsonl"
		traj_mix_stem = Path(mix_source_path).stem
		traj_mix_component_path = prepared_dir / f"{traj_mix_stem}.mix_component.train.jsonl"
		traj_mix_component_swift_train_path = prepared_dir / f"{traj_mix_stem}.mix_component.swift.train.jsonl"
		mix_manifest_path = prepared_dir / f"{traj_mix_stem}.mix_component.manifest.json"
	trajectory_eval_path: Optional[Path] = None
	trajectory_eval_manifest_path: Optional[Path] = None
	trajectory_eval_swift_path: Optional[Path] = None
	trajectory_eval_source_stem = ""
	if config.trajectory_eval_jsonl_path:
		source_path = Path(config.trajectory_eval_jsonl_path)
		trajectory_eval_source_stem = source_path.stem
		trajectory_eval_path = prepared_dir / f"{source_path.stem}.trajectory_eval.eval.jsonl"
	elif config.trajectory_eval_source_path:
		source_path = Path(config.trajectory_eval_source_path)
		trajectory_eval_source_stem = source_path.stem
		trajectory_eval_path = prepared_dir / f"{source_path.stem}.interval{config.trajectory_eval_split_interval}.eval.jsonl"
	if trajectory_eval_path is not None:
		trajectory_eval_manifest_path = prepared_dir / f"{trajectory_eval_source_stem}.trajectory_eval_manifest.json"
		trajectory_eval_swift_path = prepared_dir / f"{trajectory_eval_source_stem}.trajectory_eval.swift.eval.jsonl"
	return {
		"prepared_dir": prepared_dir,
		"component_train_split_path": component_train_split_path,
		"component_split_manifest_path": component_split_manifest_path,
		"vqa_mix_component_path": vqa_mix_component_path,
		"train_split_path": train_split_path,
		"eval_split_path": eval_split_path,
		"swift_train_path": swift_train_path,
		"swift_eval_path": swift_eval_path,
		"split_manifest_path": split_manifest_path,
		"traj_mix_component_path": traj_mix_component_path,
		"traj_mix_component_swift_train_path": traj_mix_component_swift_train_path,
		"mix_manifest_path": mix_manifest_path,
		"fsdp_config_path": fsdp_config_path,
		"trajectory_eval_path": trajectory_eval_path,
		"trajectory_eval_manifest_path": trajectory_eval_manifest_path,
		"trajectory_eval_swift_path": trajectory_eval_swift_path,
	}


def resolve_optional_path(path_value: str) -> str:
	if not path_value:
		return ""
	path = Path(path_value)
	if path.is_absolute():
		return str(path)
	return str((Path(__file__).resolve().parent / path).resolve())


def make_abs_path(base_path: Path, media_path: str) -> str:
	if media_path.startswith("obs://"):
		return media_path
	if os.path.isabs(media_path):
		return media_path
	return os.path.join(str(base_path), media_path)


def build_messages(item: Dict[str, Any], data_root: str) -> List[Dict[str, Any]]:
	images = item.get("image") or []
	if isinstance(images, str):
		images = [images]

	videos = item.get("video") or []
	if isinstance(videos, str):
		videos = [videos]

	base_path = Path(item.get("data_path") or data_root or "")
	image_pool = [{"type": "image", "image": make_abs_path(base_path, image)} for image in images]
	video_pool = [{"type": "video", "video": make_abs_path(base_path, video)} for video in videos]

	messages: List[Dict[str, Any]] = []
	for turn in item["conversations"]:
		if turn["from"] == "human":
			role = "user"
		elif turn["from"] == "gpt":
			role = "assistant"
		elif turn["from"] == "system":
			role = "system"
		else:
			raise ValueError(f"Unknown role: {turn['from']}")

		text = turn["value"]
		if role == "user":
			content = []
			for segment in re.split(r"(<image>|<video>)", text):
				if segment == "<image>":
					if not image_pool:
						raise ValueError("Number of <image> placeholders exceeds provided images")
					content.append(image_pool.pop(0))
				elif segment == "<video>":
					if not video_pool:
						raise ValueError("Number of <video> placeholders exceeds provided videos")
					content.append(video_pool.pop(0))
				elif segment.strip():
					content.append({"type": "text", "text": segment.strip()})
			messages.append({"role": role, "content": content})
		else:
			messages.append({"role": role, "content": normalize_non_user_message_content(role, text)})

	messages = ensure_default_system_message(messages)

	if image_pool:
		raise ValueError(f"{len(image_pool)} image(s) remain unused after placeholder replacement")
	if video_pool:
		raise ValueError(f"{len(video_pool)} video(s) remain unused after placeholder replacement")
	return messages


def build_swift_dataset_row(item: Dict[str, Any], data_root: str, row_id: str) -> Dict[str, Any]:
	messages = build_messages(item, data_root)
	swift_messages: List[Dict[str, str]] = []
	images: List[str] = []
	videos: List[str] = []
	for message in messages:
		role = str(message["role"])
		content = message.get("content", "")
		if isinstance(content, str):
			swift_messages.append({"role": role, "content": content})
			continue

		text_parts: List[str] = []
		for element in content:
			element_type = element.get("type")
			if element_type == "text":
				text_parts.append(str(element.get("text", "")))
				continue
			if element_type == "image":
				text_parts.append("<image>")
				images.append(str(element.get("image", "")))
				continue
			if element_type == "video":
				text_parts.append("<video>")
				videos.append(str(element.get("video", "")))
				continue
			raise ValueError(f"Unsupported multimodal element in sample {row_id}: {element}")
		swift_messages.append({"role": role, "content": "".join(text_parts)})

	row: Dict[str, Any] = {"id": row_id, "messages": swift_messages}
	if images:
		row["images"] = images
	if videos:
		row["videos"] = videos
	return row


def iter_jsonl_records(path: Path):
	with path.open("r", encoding="utf-8") as handle:
		for line in handle:
			if not line.strip():
				continue
			yield json.loads(line)


def convert_jsonl_to_swift(
	source_path: Path,
	output_path: Path,
	data_root: str,
	split_name: str,
	max_records: int = 0,
) -> int:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	if is_rank_zero():
		limit = max_records if max_records > 0 else "all"
		print(
			f"=== 开始转换 Swift 数据集: split={split_name}, source={source_path}, "
			f"target={output_path}, limit={limit} ==="
		)
	count = 0
	with output_path.open("w", encoding="utf-8") as handle:
		for index, item in enumerate(iter_jsonl_records(source_path)):
			row_id = item.get("id") or f"{split_name}_{index}"
			try:
				swift_row = build_swift_dataset_row(item, data_root, str(row_id))
			except Exception as exc:
				raise ValueError(f"Failed to convert sample {row_id}: {exc}") from exc
			handle.write(json.dumps(swift_row, ensure_ascii=False) + "\n")
			count += 1
			if is_rank_zero() and count % SWIFT_CONVERSION_PROGRESS_INTERVAL == 0:
				print(
					f"=== Swift 数据集转换进度: split={split_name}, written={count}, "
					f"source={source_path.name} ==="
				)
			if max_records > 0 and count >= max_records:
				break
	if is_rank_zero():
		print(f"=== Swift 数据集转换完成: split={split_name}, written={count}, target={output_path} ===")
	return count


def write_fsdp_config(config: TrainConfig, path: Path) -> None:
	fsdp_config = {
		"fsdp": f"{config.fsdp_mode} auto_wrap",
		"fsdp_config": {
			"fsdp_version": 2,
			"reshard_after_forward": config.fsdp_mode != "shard_grad_op",
			"auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
			"transformer_layer_cls_to_wrap": list(config.fsdp_transformer_layer_cls_to_wrap),
			"backward_prefetch": config.fsdp_backward_prefetch,
			"forward_prefetch": config.fsdp_forward_prefetch,
			"limit_all_gathers": config.fsdp_limit_all_gathers,
			"use_orig_params": config.fsdp_use_orig_params,
			"cpu_ram_efficient_loading": config.fsdp_cpu_ram_efficient_loading,
			"sync_module_states": config.fsdp_sync_module_states,
			"activation_checkpointing": config.fsdp_activation_checkpointing,
			"state_dict_type": config.fsdp_state_dict_type,
		},
	}
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(fsdp_config, handle, indent=2)
		handle.write("\n")


def prepare_datasets(config: TrainConfig, force: bool = False) -> Dict[str, Path]:
	paths = get_output_paths(config)
	prepared_data_signature = get_prepared_data_signature()
	if is_rank_zero():
		print(
			f"=== 开始准备 swift_data: task={config.task_name}, output_dir={config.output_dir}, "
			f"prepared_dir={paths['prepared_dir']}, force={force} ==="
		)
	required_files = [
		paths["train_split_path"],
		paths["eval_split_path"],
		paths["swift_train_path"],
		paths["swift_eval_path"],
		paths["split_manifest_path"],
		paths["fsdp_config_path"],
	]
	if paths.get("traj_mix_component_path") is not None:
		required_files.extend(
			[
				paths["component_train_split_path"],
				paths["component_split_manifest_path"],
				paths["vqa_mix_component_path"],
				paths["mix_manifest_path"],
			]
		)
		if requires_nonempty_traj_mix_component(config):
			required_files.extend(
				[
					paths["traj_mix_component_path"],
					paths["traj_mix_component_swift_train_path"],
				]
			)
	trajectory_eval_path = paths.get("trajectory_eval_path")
	trajectory_eval_manifest_path = paths.get("trajectory_eval_manifest_path")
	trajectory_eval_swift_path = paths.get("trajectory_eval_swift_path")
	if trajectory_eval_path is not None and (config.trajectory_eval_source_path or config.trajectory_eval_jsonl_path):
		required_files.append(trajectory_eval_path)
		if trajectory_eval_manifest_path is not None:
			required_files.append(trajectory_eval_manifest_path)
		if trajectory_eval_swift_path is not None:
			required_files.append(trajectory_eval_swift_path)

	if not force and all(path.exists() and path.stat().st_size > 0 for path in required_files):
		if prepared_data_signature_matches(paths["split_manifest_path"]):
			if is_rank_zero():
				print(f"=== 复用已有 swift_data 缓存: {paths['prepared_dir']} ===")
			return paths
		if is_rank_zero():
			print("=== 检测到 prepared data 签名变更，重新生成 swift_data 缓存 ===")

	if is_rank_zero():
		print(f"=== 数据准备阶段 1/4: 生成基础 train/eval split, source={config.train_jsonl_path} ===")

	base_manifest = prepare_supervised_splits(
		source_path=Path(config.train_jsonl_path),
		task_name=config.task_name,
		train_output_path=paths["component_train_split_path"],
		eval_output_path=paths["eval_split_path"],
		manifest_path=paths["component_split_manifest_path"],
		waypoint_count=config.waypoint_count,
		split_mode=config.split_mode,
		split_interval=config.split_interval,
		eval_ratio=config.eval_ratio,
		seed=config.seed,
		train_source_path=Path(config.train_split_path) if config.train_split_path else None,
		eval_source_path=Path(config.eval_split_path) if config.eval_split_path else None,
	)
	base_manifest["prepared_data_signature"] = prepared_data_signature
	write_json(paths["component_split_manifest_path"], base_manifest)
	mix_source_path = config.mix_traj_source_path or config.trajectory_eval_source_path
	mix_manifest: Optional[Dict[str, Any]] = None
	manifest = base_manifest
	if paths.get("traj_mix_component_path") is not None and mix_source_path:
		if is_rank_zero():
			print(
				f"=== 数据准备阶段 2/4: 生成混合训练集, mixing_ratio={config.mixing_ratio}, "
				f"traj_source={mix_source_path} ==="
			)
		mix_manifest = prepare_mixed_vqa_training_set(
			vqa_train_path=paths["component_train_split_path"],
			vqa_component_output_path=paths["vqa_mix_component_path"],
			traj_source_path=Path(mix_source_path),
			output_path=paths["train_split_path"],
			traj_component_output_path=paths["traj_mix_component_path"],
			manifest_path=paths["mix_manifest_path"],
			waypoint_count=config.waypoint_count,
			split_interval=config.split_interval,
			mixing_ratio=config.mixing_ratio,
			exclude_interval_holdout=not config.mix_traj_source_pre_split,
		)
		mix_manifest["prepared_data_signature"] = prepared_data_signature
		if paths["mix_manifest_path"] is not None:
			write_json(paths["mix_manifest_path"], mix_manifest)
		manifest = {
			"task_name": config.task_name,
			"source_path": str(config.train_jsonl_path),
			"split_mode": config.split_mode,
			"split_interval": config.split_interval,
			"seed": config.seed,
			"waypoint_count": config.waypoint_count,
			"mixing_ratio": config.mixing_ratio,
			"mix_traj_source_path": str(mix_source_path),
			"mix_traj_source_pre_split": config.mix_traj_source_pre_split,
			"train_records": mix_manifest["mixed_train_records"],
			"eval_records": base_manifest["eval_records"],
			"vqa_component": base_manifest,
			"traj_mix_component": mix_manifest,
			"prepared_data_signature": prepared_data_signature,
		}
	write_json(paths["split_manifest_path"], manifest)
	if is_rank_zero():
		print("=== 数据准备阶段 3/4: 转换为 ms-swift JSONL ===")
	train_swift_count = convert_jsonl_to_swift(
		source_path=paths["train_split_path"],
		output_path=paths["swift_train_path"],
		data_root=config.data_root,
		split_name="train",
	)
	traj_mix_component_swift_count = 0
	if path_has_records(paths.get("traj_mix_component_path")) and paths.get("traj_mix_component_swift_train_path") is not None:
		traj_mix_component_swift_count = convert_jsonl_to_swift(
			source_path=paths["traj_mix_component_path"],
			output_path=paths["traj_mix_component_swift_train_path"],
			data_root=config.data_root,
			split_name="traj_train",
		)
	eval_swift_count = convert_jsonl_to_swift(
		source_path=paths["eval_split_path"],
		output_path=paths["swift_eval_path"],
		data_root=config.data_root,
		split_name="eval",
		max_records=config.max_evaluation_examples,
	)
	write_fsdp_config(config, paths["fsdp_config_path"])

	if is_rank_zero():
		print("=== 数据准备阶段 4/4: 准备 trajectory eval 与辅助文件 ===")
	if config.trajectory_eval_source_path and trajectory_eval_path is not None and trajectory_eval_manifest_path is not None:
		prepare_trajectory_eval_split(
			source_path=Path(config.trajectory_eval_source_path),
			output_path=trajectory_eval_path,
			manifest_path=trajectory_eval_manifest_path,
			waypoint_count=config.waypoint_count,
			split_interval=config.trajectory_eval_split_interval,
			max_samples=config.trajectory_eval_max_samples,
		)
	elif config.trajectory_eval_jsonl_path and trajectory_eval_path is not None and trajectory_eval_manifest_path is not None:
		trajectory_eval_stats = normalize_records_to_jsonl(
			source_path=Path(config.trajectory_eval_jsonl_path),
			output_path=trajectory_eval_path,
			task_name="traj",
			waypoint_count=config.waypoint_count,
		)
		trajectory_eval_manifest = {
			"task_name": "trajectory_eval",
			"split_mode": "explicit",
			"source_path": str(config.trajectory_eval_jsonl_path),
			"output_path": str(trajectory_eval_path),
			"waypoint_count": config.waypoint_count,
			"selected_records": trajectory_eval_stats["normalized_records"],
			"stats": trajectory_eval_stats,
			"prepared_data_signature": prepared_data_signature,
		}
		write_json(trajectory_eval_manifest_path, trajectory_eval_manifest)
	if trajectory_eval_path is not None and trajectory_eval_swift_path is not None and trajectory_eval_path.exists():
		convert_jsonl_to_swift(
			source_path=trajectory_eval_path,
			output_path=trajectory_eval_swift_path,
			data_root=config.data_root,
			split_name="trajectory_eval",
			max_records=config.trajectory_eval_max_samples,
		)

	if is_rank_zero():
		world_size = int(os.environ.get("WORLD_SIZE", "1"))
		effective_batch_size = (
			config.per_device_train_batch_size * world_size * config.gradient_accumulation_steps
		)
		mix_summary = ""
		if mix_manifest is not None:
			mix_summary = (
				f", mixing_ratio={config.mixing_ratio}, mixed_vqa={mix_manifest['selected_vqa_records']}, "
				f"mixed_traj={mix_manifest['selected_traj_records']}"
			)
		print(
			f"=== 数据集切分完成: train={manifest['train_records']}, eval={manifest['eval_records']}, "
			f"swift_train={train_swift_count}, swift_eval={eval_swift_count}, split_mode={config.split_mode}{mix_summary} ==="
		)
		if traj_mix_component_swift_count > 0:
			print(f"=== Traj warmup 训练集已准备: swift_train={traj_mix_component_swift_count} ===")
		if trajectory_eval_path is not None and trajectory_eval_path.exists():
			print(f"=== 轨迹评测集已准备: {trajectory_eval_path} ===")
		print(
			f"=== Effective batch size: {config.per_device_train_batch_size} x {world_size} x "
			f"{config.gradient_accumulation_steps} = {effective_batch_size} ==="
		)

	return paths


def ensure_prepared(config: TrainConfig, force_prepare: bool = False, skip_prepare: bool = False) -> Dict[str, Path]:
	paths = get_output_paths(config)
	wait_paths = [paths["swift_train_path"], paths["swift_eval_path"], paths["fsdp_config_path"], paths["split_manifest_path"]]
	traj_mix_component_swift_train_path = paths.get("traj_mix_component_swift_train_path")
	if traj_mix_component_swift_train_path is not None and requires_nonempty_traj_mix_component(config):
		wait_paths.append(traj_mix_component_swift_train_path)
	trajectory_eval_path = paths.get("trajectory_eval_path")
	if trajectory_eval_path is not None and (config.trajectory_eval_source_path or config.trajectory_eval_jsonl_path):
		wait_paths.append(trajectory_eval_path)
		trajectory_eval_manifest_path = paths.get("trajectory_eval_manifest_path")
		if trajectory_eval_manifest_path is not None:
			wait_paths.append(trajectory_eval_manifest_path)
		trajectory_eval_swift_path = paths.get("trajectory_eval_swift_path")
		if trajectory_eval_swift_path is not None:
			wait_paths.append(trajectory_eval_swift_path)
	if skip_prepare:
		if is_rank_zero():
			missing_paths = [path for path in wait_paths if not path_has_records(path)]
			if missing_paths:
				missing_preview = ", ".join(str(path) for path in missing_paths[:4])
				raise FileNotFoundError(
					"skip_prepare was requested but prepared files are missing or empty: "
					f"{missing_preview}"
				)
		for path in wait_paths:
			wait_for_file(path)
		return paths

	if is_rank_zero():
		prepare_datasets(config, force=force_prepare)
	else:
		for path in wait_paths:
			wait_for_file(path)
	return paths


def build_swift_args(
	config: TrainConfig,
	prepared_paths: Dict[str, Path],
	run_name: str,
	train_dataset_path: Optional[Path] = None,
	val_dataset_path: Optional[Path] = None,
) -> List[str]:
	logging_dir = config.logging_dir or str(Path(config.output_dir) / "logs")
	train_dataset = train_dataset_path or prepared_paths["swift_train_path"]
	if val_dataset_path is not None:
		val_dataset = val_dataset_path
	elif use_trajectory_eval_as_validation(config, prepared_paths):
		val_dataset = prepared_paths["trajectory_eval_swift_path"]
	else:
		val_dataset = prepared_paths["swift_eval_path"]
	args = [
		"--model", config.model_path,
		"--model_type", "qwen2_5_vl",
		"--template", "qwen2_5_vl",
		"--do_train", "true",
		"--dataset", str(train_dataset),
		"--val_dataset", str(val_dataset),
		"--split_dataset_ratio", "0",
		"--dataset_num_proc", str(config.dataset_num_proc),
		"--tuner_type", config.tuner_type,
		"--freeze_vit", stringify_bool(config.freeze_vision),
		"--freeze_aligner", stringify_bool(config.freeze_vision),
		"--freeze_llm", "false",
		"--torch_dtype", "bfloat16" if config.bf16 else "float32",
		"--bf16", stringify_bool(config.bf16),
		"--attn_impl", config.attn_implementation,
		"--gradient_checkpointing", stringify_bool(config.gradient_checkpointing),
		"--ddp_backend", config.ddp_backend,
		"--per_device_train_batch_size", str(config.per_device_train_batch_size),
		"--per_device_eval_batch_size", str(config.per_device_eval_batch_size),
		"--gradient_accumulation_steps", str(config.gradient_accumulation_steps),
		"--num_train_epochs", str(config.epochs),
		"--learning_rate", str(config.learning_rate),
		"--weight_decay", str(config.weight_decay),
		"--warmup_ratio", str(config.warmup_ratio),
		"--max_grad_norm", str(config.max_grad_norm),
		"--optim", config.optim,
		"--lr_scheduler_type", config.lr_scheduler_type,
		"--dataloader_num_workers", str(config.dataloader_num_workers),
		"--logging_steps", str(config.logging_steps),
		"--eval_steps", str(config.eval_steps),
		"--save_steps", str(config.save_steps),
		"--save_strategy", config.save_strategy,
		"--save_total_limit", str(config.save_total_limit),
		"--save_only_model", stringify_bool(config.save_only_model),
		"--seed", str(config.seed),
		"--report_to", config.report_to,
		"--run_name", run_name,
		"--output_dir", config.output_dir,
		"--logging_dir", logging_dir,
		"--add_version", "false",
		"--max_length", str(config.max_length),
	]
	if config.max_steps > 0:
		args.extend(["--max_steps", str(config.max_steps)])
	if config.resume_from_checkpoint:
		args.extend(["--resume_from_checkpoint", config.resume_from_checkpoint])
	if config.deepspeed_config and os.path.isfile(config.deepspeed_config):
		args.extend(["--deepspeed", config.deepspeed_config])
	elif config.use_fsdp and config.tuner_type == "full":
		args.extend(["--fsdp", str(prepared_paths["fsdp_config_path"])])
	return args


def load_config_from_env() -> TrainConfig:
	config = TrainConfig()
	if os.environ.get("TASK_NAME"):
		config.task_name = os.environ["TASK_NAME"].strip().lower()
	if os.environ.get("WAYPOINT_COUNT"):
		config.waypoint_count = int(os.environ["WAYPOINT_COUNT"])
	if os.environ.get("SPLIT_MODE"):
		config.split_mode = os.environ["SPLIT_MODE"].strip().lower()
	if os.environ.get("SPLIT_INTERVAL"):
		config.split_interval = int(os.environ["SPLIT_INTERVAL"])
	if os.environ.get("TRAIN_SPLIT_PATH"):
		config.train_split_path = resolve_optional_path(os.environ["TRAIN_SPLIT_PATH"].strip())
	if os.environ.get("EVAL_SPLIT_PATH"):
		config.eval_split_path = resolve_optional_path(os.environ["EVAL_SPLIT_PATH"].strip())
	if os.environ.get("MIXING_RATIO"):
		config.mixing_ratio = os.environ["MIXING_RATIO"].strip()
	if os.environ.get("MIX_TRAJ_SOURCE_PATH"):
		config.mix_traj_source_path = resolve_optional_path(os.environ["MIX_TRAJ_SOURCE_PATH"].strip())
	config.mix_traj_source_pre_split = parse_bool_env("MIX_TRAJ_SOURCE_PRE_SPLIT", config.mix_traj_source_pre_split)
	if os.environ.get("TRAJECTORY_EVAL_SOURCE_PATH"):
		config.trajectory_eval_source_path = resolve_optional_path(os.environ["TRAJECTORY_EVAL_SOURCE_PATH"].strip())
	if os.environ.get("TRAJECTORY_EVAL_JSONL_PATH"):
		config.trajectory_eval_jsonl_path = resolve_optional_path(os.environ["TRAJECTORY_EVAL_JSONL_PATH"].strip())
	if os.environ.get("TRAJECTORY_EVAL_SPLIT_INTERVAL"):
		config.trajectory_eval_split_interval = int(os.environ["TRAJECTORY_EVAL_SPLIT_INTERVAL"])
	if os.environ.get("TRAJECTORY_EVAL_MAX_SAMPLES"):
		config.trajectory_eval_max_samples = int(os.environ["TRAJECTORY_EVAL_MAX_SAMPLES"])
	if os.environ.get("TRAIN_TRAJ_FIRST_STEPS"):
		config.train_traj_first_steps = int(os.environ["TRAIN_TRAJ_FIRST_STEPS"])

	if config.task_name == "coc":
		config.train_jsonl_path = DEFAULT_COC_JSONL_PATH
		config.dataset_name = "navsim_coc_8pt"
		if not config.trajectory_eval_source_path and not config.trajectory_eval_jsonl_path:
			config.trajectory_eval_jsonl_path = DEFAULT_TRAJECTORY_EVAL_JSONL_PATH
		if config.trajectory_eval_max_samples <= 0:
			config.trajectory_eval_max_samples = DEFAULT_TRAJECTORY_EVAL_RECORDS
	elif config.task_name in {"traj", "trajectory"}:
		config.dataset_name = "navsim_traj_8pt"
	else:
		config.dataset_name = "recogdrive_vqa"
		if not config.trajectory_eval_source_path and not config.trajectory_eval_jsonl_path:
			config.trajectory_eval_jsonl_path = DEFAULT_TRAJECTORY_EVAL_JSONL_PATH
		if config.mixing_ratio and not config.mix_traj_source_path:
			config.mix_traj_source_path = DEFAULT_TRAJECTORY_MIX_TRAIN_PATH
			config.mix_traj_source_pre_split = True

	if config.mixing_ratio and config.task_name != "vqa":
		raise ValueError("mixing_ratio is currently only supported for task_name=vqa")

	if os.environ.get("MODEL_PATH"):
		config.model_path = os.environ["MODEL_PATH"]
	if os.environ.get("TRAIN_JSONL_PATH"):
		config.train_jsonl_path = os.environ["TRAIN_JSONL_PATH"]
	if os.environ.get("OUTPUT_DIR"):
		config.output_dir = os.environ["OUTPUT_DIR"]
	if os.environ.get("TUNER_TYPE"):
		config.tuner_type = os.environ["TUNER_TYPE"]
	if os.environ.get("PER_DEVICE_TRAIN_BATCH_SIZE"):
		config.per_device_train_batch_size = int(os.environ["PER_DEVICE_TRAIN_BATCH_SIZE"])
	if os.environ.get("PER_DEVICE_EVAL_BATCH_SIZE"):
		config.per_device_eval_batch_size = int(os.environ["PER_DEVICE_EVAL_BATCH_SIZE"])
	if os.environ.get("GRADIENT_ACCUMULATION_STEPS"):
		config.gradient_accumulation_steps = int(os.environ["GRADIENT_ACCUMULATION_STEPS"])
	if os.environ.get("EPOCHS"):
		config.epochs = int(os.environ["EPOCHS"])
	if os.environ.get("LEARNING_RATE"):
		config.learning_rate = float(os.environ["LEARNING_RATE"])
	if os.environ.get("SAMPLING_RATE"):
		config.sampling_rate = float(os.environ["SAMPLING_RATE"])
	if os.environ.get("DEEPSPEED_CONFIG"):
		config.deepspeed_config = resolve_optional_path(os.environ["DEEPSPEED_CONFIG"])
	if os.environ.get("EVAL_RATIO"):
		config.eval_ratio = float(os.environ["EVAL_RATIO"])
	if os.environ.get("LOGGING_STEPS"):
		config.logging_steps = int(os.environ["LOGGING_STEPS"])
	if os.environ.get("EVAL_STEPS"):
		config.eval_steps = int(os.environ["EVAL_STEPS"])
	if os.environ.get("SAVE_STEPS"):
		config.save_steps = int(os.environ["SAVE_STEPS"])
	if os.environ.get("SAVE_STRATEGY"):
		config.save_strategy = os.environ["SAVE_STRATEGY"]
	config.save_only_model = parse_bool_env("SAVE_ONLY_MODEL", config.save_only_model)
	if os.environ.get("MAX_STEPS"):
		config.max_steps = int(os.environ["MAX_STEPS"])
	if os.environ.get("MAX_EVALUATION_EXAMPLES"):
		config.max_evaluation_examples = int(os.environ["MAX_EVALUATION_EXAMPLES"])
	if os.environ.get("WEIGHT_DECAY"):
		config.weight_decay = float(os.environ["WEIGHT_DECAY"])
	if os.environ.get("WARMUP_RATIO"):
		config.warmup_ratio = float(os.environ["WARMUP_RATIO"])
	if os.environ.get("MAX_GRAD_NORM"):
		config.max_grad_norm = float(os.environ["MAX_GRAD_NORM"])
	if os.environ.get("DATALOADER_NUM_WORKERS"):
		config.dataloader_num_workers = int(os.environ["DATALOADER_NUM_WORKERS"])
	if os.environ.get("SAVE_TOTAL_LIMIT"):
		config.save_total_limit = int(os.environ["SAVE_TOTAL_LIMIT"])
	if os.environ.get("DATA_ROOT"):
		config.data_root = os.environ["DATA_ROOT"]
	if os.environ.get("DATASET_NAME"):
		config.dataset_name = os.environ["DATASET_NAME"]
	if os.environ.get("ATTN_IMPLEMENTATION"):
		config.attn_implementation = os.environ["ATTN_IMPLEMENTATION"]
	if os.environ.get("OPTIM"):
		config.optim = os.environ["OPTIM"]
	if os.environ.get("REPORT_TO"):
		config.report_to = os.environ["REPORT_TO"]
	config.freeze_vision = parse_bool_env("FREEZE_VISION", config.freeze_vision)
	config.use_fsdp = parse_bool_env("USE_FSDP", config.use_fsdp)
	if os.environ.get("FSDP_MODE"):
		config.fsdp_mode = os.environ["FSDP_MODE"]
	if os.environ.get("FSDP_BACKWARD_PREFETCH"):
		config.fsdp_backward_prefetch = os.environ["FSDP_BACKWARD_PREFETCH"]
	config.fsdp_forward_prefetch = parse_bool_env("FSDP_FORWARD_PREFETCH", config.fsdp_forward_prefetch)
	config.fsdp_limit_all_gathers = parse_bool_env("FSDP_LIMIT_ALL_GATHERS", config.fsdp_limit_all_gathers)
	config.fsdp_use_orig_params = parse_bool_env("FSDP_USE_ORIG_PARAMS", config.fsdp_use_orig_params)
	config.fsdp_cpu_ram_efficient_loading = parse_bool_env(
		"FSDP_CPU_RAM_EFFICIENT_LOADING", config.fsdp_cpu_ram_efficient_loading
	)
	config.fsdp_sync_module_states = parse_bool_env("FSDP_SYNC_MODULE_STATES", config.fsdp_sync_module_states)
	config.fsdp_activation_checkpointing = parse_bool_env(
		"FSDP_ACTIVATION_CHECKPOINTING", config.fsdp_activation_checkpointing
	)
	if os.environ.get("FSDP_STATE_DICT_TYPE"):
		config.fsdp_state_dict_type = os.environ["FSDP_STATE_DICT_TYPE"]
	config.merge_final_fsdp_weights = parse_bool_env(
		"MERGE_FINAL_FSDP_WEIGHTS", config.merge_final_fsdp_weights
	)
	if os.environ.get("MAX_LENGTH"):
		config.max_length = int(os.environ["MAX_LENGTH"])
	if os.environ.get("MAX_GENERATION_EVALUATION_EXAMPLES"):
		config.max_generation_evaluation_examples = int(os.environ["MAX_GENERATION_EVALUATION_EXAMPLES"])
	if os.environ.get("GENERATION_MAX_NEW_TOKENS"):
		config.generation_max_new_tokens = int(os.environ["GENERATION_MAX_NEW_TOKENS"])
	if os.environ.get("STEP_GENERATION_MAX_SAMPLES"):
		config.step_generation_max_samples = int(os.environ["STEP_GENERATION_MAX_SAMPLES"])
	if os.environ.get("STEP_GENERATION_MAX_NEW_TOKENS"):
		config.step_generation_max_new_tokens = int(os.environ["STEP_GENERATION_MAX_NEW_TOKENS"])
	if os.environ.get("TRAIN_GENERATION_EVAL_MAX_SAMPLES"):
		config.train_generation_eval_max_samples = int(os.environ["TRAIN_GENERATION_EVAL_MAX_SAMPLES"])
	if os.environ.get("WANDB_PREDICTION_TABLE_ROWS"):
		config.wandb_prediction_table_rows = int(os.environ["WANDB_PREDICTION_TABLE_ROWS"])
	if os.environ.get("DATASET_NUM_PROC"):
		config.dataset_num_proc = int(os.environ["DATASET_NUM_PROC"])
	config.gradient_checkpointing = parse_bool_env("GRADIENT_CHECKPOINTING", config.gradient_checkpointing)
	if os.environ.get("DDP_BACKEND"):
		config.ddp_backend = os.environ["DDP_BACKEND"]
	if os.environ.get("LR_SCHEDULER_TYPE"):
		config.lr_scheduler_type = os.environ["LR_SCHEDULER_TYPE"]
	if os.environ.get("LOGGING_DIR"):
		config.logging_dir = os.environ["LOGGING_DIR"]
	if os.environ.get("RESUME_FROM_CHECKPOINT"):
		resume_from_checkpoint = os.environ["RESUME_FROM_CHECKPOINT"].strip()
		if resume_from_checkpoint and resume_from_checkpoint.lower() != "auto":
			config.resume_from_checkpoint = resolve_optional_path(resume_from_checkpoint)
	config.auto_resume = parse_bool_env("AUTO_RESUME", config.auto_resume)
	wandb_run_id = normalize_optional_env_var("WANDB_RUN_ID")
	if wandb_run_id:
		config.wandb_run_id = wandb_run_id
	wandb_resume = normalize_optional_env_var("WANDB_RESUME")
	if wandb_resume:
		config.wandb_resume = wandb_resume

	if config.train_jsonl_path:
		config.train_jsonl_path = resolve_optional_path(config.train_jsonl_path)
	if config.train_split_path and not Path(config.train_split_path).exists():
		raise FileNotFoundError(f"Train split path does not exist: {config.train_split_path}")
	if config.eval_split_path and not Path(config.eval_split_path).exists():
		raise FileNotFoundError(f"Eval split path does not exist: {config.eval_split_path}")
	if config.mix_traj_source_path and not Path(config.mix_traj_source_path).exists():
		raise FileNotFoundError(f"Mix trajectory source does not exist: {config.mix_traj_source_path}")
	if config.trajectory_eval_jsonl_path and not Path(config.trajectory_eval_jsonl_path).exists():
		raise FileNotFoundError(f"Trajectory eval JSONL does not exist: {config.trajectory_eval_jsonl_path}")
	if config.trajectory_eval_source_path and not Path(config.trajectory_eval_source_path).exists():
		raise FileNotFoundError(f"Trajectory eval source does not exist: {config.trajectory_eval_source_path}")

	return config


def main() -> None:
	import argparse

	parser = argparse.ArgumentParser(description="RecogDrive full-parameter SFT with ms-swift")
	parser.add_argument("--prepare-only", action="store_true", help="Only prepare train/eval JSONL files for ms-swift")
	parser.add_argument("--skip-prepare", action="store_true", help="Skip dataset preparation and reuse existing prepared files")
	parser.add_argument("--force-prepare", action="store_true", help="Regenerate prepared files even if they already exist")
	args = parser.parse_args()

	config = load_config_from_env()
	if args.prepare_only:
		run_name = os.environ.get("WANDB_NAME") or build_run_name(config)
		if is_rank_zero():
			print("=" * 60)
			print("=== 数据准备配置 ===")
			for key, value in config.to_dict().items():
				print(f"  {key}: {value}")
			print(f"  wandb_name: {run_name}")
			print(f"  wandb_run_id: {os.environ.get('WANDB_RUN_ID', '')}")
			print("=" * 60)

		prepared_paths = ensure_prepared(config, force_prepare=args.force_prepare, skip_prepare=args.skip_prepare)
		if is_rank_zero():
			print(f"=== 数据准备完成: {prepared_paths['prepared_dir']} ===")
		return

	from swift.pipelines.train.sft import sft_main

	resolve_resume_from_checkpoint(config)
	register_resume_safe_globals()
	run_name = configure_wandb(config)

	if is_rank_zero():
		print("=" * 60)
		print("=== 最终训练配置(ms-swift) ===")
		for key, value in config.to_dict().items():
			print(f"  {key}: {value}")
		print(f"  wandb_name: {run_name}")
		print(f"  wandb_run_id: {os.environ.get('WANDB_RUN_ID', '')}")
		print("=" * 60)

	prepared_paths = ensure_prepared(config, force_prepare=args.force_prepare, skip_prepare=args.skip_prepare)

	apply_runtime_patches()
	final_config = config
	try:
		final_config = maybe_run_traj_warmup_phase(sft_main, config, prepared_paths, run_name)
		run_name = configure_wandb(final_config)
		if should_run_training_phase(final_config):
			run_training_phase(sft_main, final_config, prepared_paths, run_name)
		elif is_rank_zero():
			print(
				f"=== 跳过 mixed training: resume_step={load_checkpoint_global_step(final_config.resume_from_checkpoint)}, "
				f"max_steps={final_config.max_steps} ==="
			)
	finally:
		export_evaluation_results(final_config, run_name)


if __name__ == "__main__":
	main()
