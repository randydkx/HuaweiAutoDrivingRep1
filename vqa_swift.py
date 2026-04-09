import copy
import gc
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from rope2d import get_rope_index_2, get_rope_index_25, get_rope_index_3

try:
	import moxing as mox
except ImportError:
	mox = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_TRAIN_JSONL_PATH = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.singleturn_sft.jsonl"
DEFAULT_OUTPUT_DIR = "/cache/output/qwen_vqa_swift_full"
DEFAULT_MAX_TOKENS = 6000
DEFAULT_GENERATION_EVAL_EXAMPLES = 10
DEFAULT_EVAL_GENERATION_MAX_NEW_TOKENS = 1024 * 6


@dataclass
class TrainConfig:
	model_path: str = DEFAULT_MODEL_PATH
	train_jsonl_path: str = DEFAULT_TRAIN_JSONL_PATH
	output_dir: str = DEFAULT_OUTPUT_DIR
	dataset_name: str = "recogdrive"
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
	dataset_num_proc: int = 1
	gradient_checkpointing: bool = True
	ddp_backend: str = "hccl"
	lr_scheduler_type: str = "cosine"
	logging_dir: Optional[str] = None
	resume_from_checkpoint: Optional[str] = None
	auto_resume: bool = True
	wandb_run_id: Optional[str] = None
	wandb_resume: Optional[str] = None

	def to_dict(self) -> Dict[str, Any]:
		return asdict(self)


def parse_bool_env(name: str, default: bool) -> bool:
	value = os.environ.get(name)
	if value is None:
		return default
	return value.strip().lower() in {"1", "true", "yes", "on"}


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


def write_json(path: Path, payload: Dict[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(payload, handle, ensure_ascii=False, indent=2)
		handle.write("\n")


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


def prepare_generation_source(sample: Dict[str, Any]) -> Tuple[Dict[str, Any], str, str]:
	prepared = copy.deepcopy(sample)
	conversations = copy.deepcopy(prepared.get("conversations", []))
	reference = get_reference_answer(conversations)
	if conversations and conversations[-1].get("from") == "gpt":
		conversations.pop()
	prepared["conversations"] = conversations
	return prepared, get_last_human_prompt(conversations), reference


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
		resolved_content: List[Dict[str, Any]] = []
		for element in resolved_message.get("content", []):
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


def prepare_generation_inputs(processor: AutoProcessor, sample: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
	messages = build_messages(sample, sample.get("data_path", ""))
	messages = materialize_generation_messages(messages)
	prepared = processor.apply_chat_template(
		messages,
		add_generation_prompt=True,
		tokenize=True,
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


def load_generation_checkpoint(summary_row: Optional[Dict[str, Any]], output_dir: Path) -> Optional[Path]:
	for key in ["best_model_checkpoint", "last_model_checkpoint"]:
		if summary_row is not None and summary_row.get(key):
			path = Path(str(summary_row[key]))
			if path.exists():
				return path
	checkpoints = sorted(output_dir.glob("checkpoint-*"), key=lambda path: path.name)
	if checkpoints:
		return checkpoints[-1]
	return None


def export_generation_results(
	config: TrainConfig,
	run_name: str,
	prepared_paths: Dict[str, Path],
	summary_row: Optional[Dict[str, Any]],
	evaluation_rows: List[Dict[str, Any]],
) -> None:
	if not is_rank_zero() or config.max_generation_evaluation_examples <= 0:
		return

	checkpoint_path = load_generation_checkpoint(summary_row, Path(config.output_dir))
	if checkpoint_path is None:
		print("=== 跳过生成式评估导出：未找到可用 checkpoint ===")
		return

	eval_split_path = prepared_paths["eval_split_path"]
	if not eval_split_path.exists() or eval_split_path.stat().st_size == 0:
		print(f"=== 跳过生成式评估导出：未找到 eval split {eval_split_path} ===")
		return

	eval_records = read_jsonl(eval_split_path)[: config.max_generation_evaluation_examples]
	if not eval_records:
		print("=== 跳过生成式评估导出：eval split 为空 ===")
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
	model = AutoModelForImageTextToText.from_pretrained(
		str(checkpoint_path),
		dtype=torch.bfloat16 if config.bf16 else torch.float32,
		trust_remote_code=True,
		low_cpu_mem_usage=True,
		attn_implementation=config.attn_implementation,
	)
	model.to(device)
	model.eval()

	step = evaluation_rows[-1]["global_step"] if evaluation_rows else 0
	evaluation_name = (
		evaluation_rows[-1]["evaluation_name"] if evaluation_rows else f"eval_0000_step_{step}"
	)
	generation_rows: List[Dict[str, Any]] = []
	for sample in eval_records:
		try:
			source, human_prompt, reference = prepare_generation_source(sample)
			inputs = prepare_generation_inputs(processor, source, device)
			with torch.inference_mode():
				generated_ids = model.generate(
					**inputs,
					max_new_tokens=config.generation_max_new_tokens,
					do_sample=False,
				)
			prompt_len = inputs["input_ids"].shape[-1]
			generated_answer = processor.tokenizer.decode(
				generated_ids[0, prompt_len:],
				skip_special_tokens=True,
			).strip()
			generation_rows.append(
				{
					"id": sample.get("id"),
					"global_step": step,
					"run_name": run_name,
					"human_prompt": human_prompt,
					"reference_answer": reference,
					"generated_answer": generated_answer,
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
	except Exception as exc:
		training_summary["generation_export_error"] = str(exc)
		print(f"=== 生成式评估导出失败，已跳过: {exc} ===")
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

	candidates = iter_wandb_run_dirs(wandb_root)
	if candidates:
		return candidates[0]
	return None


def resolve_resume_from_checkpoint(config: TrainConfig) -> None:
	if config.resume_from_checkpoint:
		resolved_checkpoint = Path(resolve_optional_path(config.resume_from_checkpoint))
		if not resolved_checkpoint.exists():
			raise FileNotFoundError(f"Resume checkpoint does not exist: {resolved_checkpoint}")
		config.resume_from_checkpoint = str(resolved_checkpoint)
		return

	if not config.auto_resume:
		return

	latest_checkpoint = find_latest_checkpoint(Path(config.output_dir))
	if latest_checkpoint is not None:
		config.resume_from_checkpoint = str(latest_checkpoint.resolve())


def configure_wandb(config: TrainConfig) -> str:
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

		return self._concat_text_position_ids(position_ids)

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
	fsdp_config_path = prepared_dir / "swift_fsdp_config.json"
	return {
		"prepared_dir": prepared_dir,
		"train_split_path": train_split_path,
		"eval_split_path": eval_split_path,
		"swift_train_path": swift_train_path,
		"swift_eval_path": swift_eval_path,
		"fsdp_config_path": fsdp_config_path,
	}


def resolve_optional_path(path_value: str) -> str:
	if not path_value:
		return ""
	path = Path(path_value)
	if path.is_absolute():
		return str(path)
	return str((Path(__file__).resolve().parent / path).resolve())


def split_train_eval_records(records: List[Dict[str, Any]], eval_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
	if len(records) < 2:
		raise ValueError("At least 2 samples are required to create a train/eval split.")

	shuffled = [copy.deepcopy(record) for record in records]
	generator = torch.Generator()
	generator.manual_seed(seed)
	permutation = torch.randperm(len(shuffled), generator=generator).tolist()
	shuffled = [shuffled[index] for index in permutation]
	eval_count = max(1, min(int(len(shuffled) * eval_ratio), len(shuffled) - 1))
	return shuffled[eval_count:], shuffled[:eval_count]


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
			messages.append({"role": role, "content": [{"type": "text", "text": text}]})

	if image_pool:
		raise ValueError(f"{len(image_pool)} image(s) remain unused after placeholder replacement")
	if video_pool:
		raise ValueError(f"{len(video_pool)} video(s) remain unused after placeholder replacement")
	return messages


def convert_records_to_swift(records: List[Dict[str, Any]], data_root: str, split_name: str) -> List[Dict[str, Any]]:
	swift_rows: List[Dict[str, Any]] = []
	for index, item in enumerate(records):
		row_id = item.get("id") or f"{split_name}_{index}"
		try:
			messages = build_messages(item, data_root)
		except Exception as exc:
			raise ValueError(f"Failed to convert sample {row_id}: {exc}") from exc
		swift_rows.append({"id": row_id, "messages": messages})
	return swift_rows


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
	required_files = [
		paths["train_split_path"],
		paths["eval_split_path"],
		paths["swift_train_path"],
		paths["swift_eval_path"],
		paths["fsdp_config_path"],
	]

	if not force and all(path.exists() and path.stat().st_size > 0 for path in required_files):
		return paths

	raw_records = read_jsonl(Path(config.train_jsonl_path))
	train_records, eval_records = split_train_eval_records(raw_records, config.eval_ratio, config.seed)
	capped_eval_records = eval_records[: config.max_evaluation_examples]

	write_jsonl(paths["train_split_path"], train_records)
	write_jsonl(paths["eval_split_path"], eval_records)
	write_jsonl(paths["swift_train_path"], convert_records_to_swift(train_records, config.data_root, "train"))
	write_jsonl(paths["swift_eval_path"], convert_records_to_swift(capped_eval_records, config.data_root, "eval"))
	write_fsdp_config(config, paths["fsdp_config_path"])

	if is_rank_zero():
		world_size = int(os.environ.get("WORLD_SIZE", "1"))
		effective_batch_size = (
			config.per_device_train_batch_size * world_size * config.gradient_accumulation_steps
		)
		print(
			f"=== 数据集切分完成: train={len(train_records)}, eval={len(eval_records)}, "
			f"swift_eval={len(capped_eval_records)}, eval_ratio={config.eval_ratio:.2f} ==="
		)
		print(
			f"=== Effective batch size: {config.per_device_train_batch_size} x {world_size} x "
			f"{config.gradient_accumulation_steps} = {effective_batch_size} ==="
		)

	return paths


def ensure_prepared(config: TrainConfig, force_prepare: bool = False, skip_prepare: bool = False) -> Dict[str, Path]:
	paths = get_output_paths(config)
	if skip_prepare:
		for path in [paths["swift_train_path"], paths["swift_eval_path"], paths["fsdp_config_path"]]:
			wait_for_file(path)
		return paths

	if is_rank_zero():
		prepare_datasets(config, force=force_prepare)
	else:
		for path in [paths["swift_train_path"], paths["swift_eval_path"], paths["fsdp_config_path"]]:
			wait_for_file(path)
	return paths


def build_swift_args(config: TrainConfig, prepared_paths: Dict[str, Path], run_name: str) -> List[str]:
	logging_dir = config.logging_dir or str(Path(config.output_dir) / "logs")
	args = [
		"--model", config.model_path,
		"--model_type", "qwen2_5_vl",
		"--template", "qwen2_5_vl",
		"--dataset", str(prepared_paths["swift_train_path"]),
		"--val_dataset", str(prepared_paths["swift_eval_path"]),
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
	if os.environ.get("WANDB_RUN_ID"):
		config.wandb_run_id = os.environ["WANDB_RUN_ID"].strip() or None
	if os.environ.get("WANDB_RESUME"):
		config.wandb_resume = os.environ["WANDB_RESUME"].strip() or None

	return config


def main() -> None:
	import argparse
	from swift.pipelines.train.sft import sft_main

	parser = argparse.ArgumentParser(description="RecogDrive full-parameter SFT with ms-swift")
	parser.add_argument("--prepare-only", action="store_true", help="Only prepare train/eval JSONL files for ms-swift")
	parser.add_argument("--skip-prepare", action="store_true", help="Skip dataset preparation and reuse existing prepared files")
	parser.add_argument("--force-prepare", action="store_true", help="Regenerate prepared files even if they already exist")
	args = parser.parse_args()

	config = load_config_from_env()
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
	if args.prepare_only:
		if is_rank_zero():
			print(f"=== 数据准备完成: {prepared_paths['prepared_dir']} ===")
		return

	apply_runtime_patches()
	swift_args = build_swift_args(config, prepared_paths, run_name)
	try:
		sft_main(swift_args)
	finally:
		export_evaluation_results(config, run_name)


if __name__ == "__main__":
	main()
