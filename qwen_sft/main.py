import copy
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn import CrossEntropyLoss
from transformers import (
	AutoModelForImageTextToText,
	AutoProcessor,
	Trainer,
	TrainerCallback,
	TrainingArguments,
	set_seed,
)

from metrics.metric import evaluate_prediction_pairs, format_metrics, parse_planning_output
from qwen_dataset import DataCollatorForSupervisedDataset, QwenLazySupervisedDataset, load_image
from train_config import TrainConfig

try:
	import wandb
	WANDB_AVAILABLE = True
except ImportError:
	wandb = None
	WANDB_AVAILABLE = False


IGNORE_INDEX = -100


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
	with open(path, "r", encoding="utf-8") as file_obj:
		return [json.loads(line) for line in file_obj if line.strip()]


def write_jsonl(path: str, records: Sequence[Dict[str, Any]]) -> None:
	ensure_dir(os.path.dirname(path))
	with open(path, "w", encoding="utf-8") as file_obj:
		for record in records:
			file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_obs_path(path: str) -> str:
	if not isinstance(path, str):
		return path
	if path.startswith("obs://"):
		prefix = "obs://"
		rest = path[len(prefix):]
		rest = re.sub(r"/{2,}", "/", rest)
		return prefix + rest
	return re.sub(r"/{2,}", "/", path)


def format_float(value: float) -> str:
	text = f"{value:.2f}"
	if text == "-0.00":
		return "0.00"
	return text


def normalize_coc_text(text: str) -> str:
	text = re.sub(r"\s+", " ", text.strip())
	if text and text[-1] not in ".!?":
		text = text + "."
	return text


def normalize_prompt_waypoint_count(prompt: str, waypoint_count: int) -> str:
	return re.sub(
		r"\b\d+\s+new waypoints\b",
		f"{waypoint_count} new waypoints",
		prompt,
		count=1,
		flags=re.IGNORECASE,
	)


def scene_key_from_record(record: Dict[str, Any]) -> str:
	images = record.get("image") or []
	if isinstance(images, str):
		images = [images]
	if not images:
		return str(record.get("id", "unknown"))
	path = str(images[0]).replace("\\", "/")
	parts = [part for part in path.split("/") if part]
	if len(parts) >= 3:
		return parts[-3]
	return str(record.get("id", "unknown"))


def clean_single_record(
	record: Dict[str, Any],
	expected_waypoint_count: int,
) -> Tuple[Optional[Dict[str, Any]], str]:
	cleaned = copy.deepcopy(record)
	conversations = cleaned.get("conversations")
	if not isinstance(conversations, list) or len(conversations) < 2:
		return None, "invalid_conversations"

	user_turn = conversations[0]
	assistant_turn = conversations[1]
	parsed = parse_planning_output(assistant_turn.get("value", ""))
	if not parsed["is_valid"]:
		return None, "invalid_target_format"

	coc_text = str(parsed["coc"]).strip()
	trajectory = parsed["trajectory"]
	if not coc_text:
		return None, "empty_coc"
	if len(trajectory) != expected_waypoint_count:
		return None, "unexpected_waypoint_count"

	images = cleaned.get("image") or []
	if isinstance(images, str):
		images = [images]
	if not images:
		return None, "missing_image"
	cleaned["image"] = [normalize_obs_path(image_path) for image_path in images]

	user_prompt = str(user_turn.get("value", ""))
	user_turn["value"] = normalize_prompt_waypoint_count(user_prompt, expected_waypoint_count)

	normalized_trajectory = ",".join(
		f"{format_float(x)},{format_float(y)}" for x, y in trajectory
	)
	assistant_turn["value"] = (
		f"coc:{normalize_coc_text(coc_text)}\n"
		f"trajectory:{normalized_trajectory}"
	)
	return cleaned, "kept"


def detect_dominant_waypoint_count(records: Sequence[Dict[str, Any]]) -> int:
	counter: Counter[int] = Counter()
	for record in records:
		conversations = record.get("conversations") or []
		if len(conversations) < 2:
			continue
		parsed = parse_planning_output(conversations[1].get("value", ""))
		if parsed["trajectory"]:
			counter[len(parsed["trajectory"])] += 1
	if not counter:
		raise ValueError("No valid trajectory records were found in the raw dataset")
	return counter.most_common(1)[0][0]


def clean_dataset(
	raw_jsonl_path: str,
	expected_waypoint_count: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
	raw_records = read_jsonl(raw_jsonl_path)
	dominant_waypoint_count = (
		expected_waypoint_count
		if expected_waypoint_count is not None
		else detect_dominant_waypoint_count(raw_records)
	)

	cleaned_records: List[Dict[str, Any]] = []
	reason_counter: Counter[str] = Counter()
	for record in raw_records:
		cleaned_record, reason = clean_single_record(record, dominant_waypoint_count)
		reason_counter[reason] += 1
		if cleaned_record is not None:
			cleaned_records.append(cleaned_record)

	stats = {
		"raw_count": len(raw_records),
		"cleaned_count": len(cleaned_records),
		"dropped_count": len(raw_records) - len(cleaned_records),
		"dominant_waypoint_count": dominant_waypoint_count,
		"reason_counter": dict(reason_counter),
	}
	return cleaned_records, stats


def split_records_by_scene(
	records: Sequence[Dict[str, Any]],
	val_ratio: float,
	seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
	scene_to_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
	for record in records:
		scene_to_records[scene_key_from_record(record)].append(record)

	scene_keys = list(scene_to_records.keys())
	random.Random(seed).shuffle(scene_keys)
	val_scene_count = max(1, int(len(scene_keys) * val_ratio))
	val_scenes = set(scene_keys[:val_scene_count])

	train_records: List[Dict[str, Any]] = []
	val_records: List[Dict[str, Any]] = []
	for scene_key, scene_records in scene_to_records.items():
		if scene_key in val_scenes:
			val_records.extend(scene_records)
		else:
			train_records.extend(scene_records)

	return train_records, val_records


def prepare_cleaned_datasets(config: TrainConfig) -> Tuple[str, str, Dict[str, Any]]:
	train_path = config.train_jsonl_path
	val_path = config.val_jsonl_path
	if train_path and val_path and os.path.exists(train_path) and os.path.exists(val_path):
		return train_path, val_path, {"source": "existing_cleaned_files"}

	cleaned_records, clean_stats = clean_dataset(
		raw_jsonl_path=config.raw_jsonl_path,
		expected_waypoint_count=config.expected_waypoint_count,
	)
	train_records, val_records = split_records_by_scene(
		cleaned_records,
		val_ratio=config.eval_ratio,
		seed=config.seed,
	)

	ensure_dir(config.cleaned_data_dir)
	train_path = os.path.join(config.cleaned_data_dir, "train.cleaned.jsonl")
	val_path = os.path.join(config.cleaned_data_dir, "val.cleaned.jsonl")
	stats_path = os.path.join(config.cleaned_data_dir, "cleaning_stats.json")

	write_jsonl(train_path, train_records)
	write_jsonl(val_path, val_records)

	split_stats = {
		"train_count": len(train_records),
		"val_count": len(val_records),
		"train_scene_count": len({scene_key_from_record(record) for record in train_records}),
		"val_scene_count": len({scene_key_from_record(record) for record in val_records}),
	}
	merged_stats = {**clean_stats, **split_stats, "source": "generated_from_raw"}
	with open(stats_path, "w", encoding="utf-8") as file_obj:
		json.dump(merged_stats, file_obj, ensure_ascii=False, indent=2)
	return train_path, val_path, merged_stats


def configure_wandb_env(config: TrainConfig, train_jsonl_path: str) -> str:
	dataset_name = os.path.splitext(os.path.basename(train_jsonl_path))[0]
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	lr_str = f"{config.learning_rate:.0e}".replace("+", "")
	run_name = config.wandb_name or (
		f"qwen2_5vl_sft_{dataset_name}_bs{config.per_device_train_batch_size}"
		f"_ep{config.epochs}_lr{lr_str}_{timestamp}"
	)

	wandb_dir = os.path.join(config.output_dir, "wandb")
	wandb_cache_dir = os.path.join(wandb_dir, ".cache")
	ensure_dir(wandb_cache_dir)

	os.environ.setdefault("WANDB_MODE", config.wandb_mode)
	os.environ.setdefault("WANDB_PROJECT", config.wandb_project)
	os.environ.setdefault("WANDB_NAME", run_name)
	os.environ.setdefault("WANDB_DIR", wandb_dir)
	os.environ.setdefault("WANDB_CACHE_DIR", wandb_cache_dir)
	return run_name


def flatten_dict(prefix: str, data: Dict[str, Any]) -> Dict[str, Any]:
	flat: Dict[str, Any] = {}
	for key, value in data.items():
		name = f"{prefix}/{key}" if prefix else key
		if isinstance(value, dict):
			flat.update(flatten_dict(name, value))
		else:
			flat[name] = value
	return flat


def is_wandb_scalar(value: Any) -> bool:
	return isinstance(value, (int, float)) and math.isfinite(float(value))


def log_wandb_metrics(wandb_run, metrics: Dict[str, Any], step: int) -> None:
	if wandb_run is None:
		return
	payload = {key: value for key, value in metrics.items() if is_wandb_scalar(value)}
	if not payload:
		return
	payload["global_step"] = step
	wandb_run.log(payload, step=step)


def define_wandb_metrics(wandb_run) -> None:
	if wandb_run is None:
		return
	wandb_run.define_metric("global_step")
	for prefix in ["train/*", "eval/*", "generation_eval/*", "final_generation_eval/*", "data/*"]:
		wandb_run.define_metric(prefix, step_metric="global_step")


def build_reason_count_table(reason_counter: Dict[str, Any]):
	if not WANDB_AVAILABLE:
		return None
	table = wandb.Table(columns=["reason", "count"])
	for reason, count in sorted(reason_counter.items()):
		table.add_data(reason, count)
	return table


def log_wandb_data_stats(wandb_run, data_stats: Dict[str, Any]) -> None:
	if wandb_run is None:
		return
	log_wandb_metrics(wandb_run, flatten_dict("data", data_stats), step=0)
	reason_counter = data_stats.get("reason_counter")
	if isinstance(reason_counter, dict) and WANDB_AVAILABLE:
		table = build_reason_count_table(reason_counter)
		if table is not None:
			wandb_run.log(
				{
					"data/reason_counts_table": table,
					"data/reason_counts_chart": wandb.plot.bar(
						table,
						"reason",
						"count",
						title="Data Cleaning Reasons",
					),
				},
				step=0,
			)


def convert_trainer_logs_to_wandb(logs: Dict[str, Any]) -> Dict[str, Any]:
	converted: Dict[str, Any] = {}
	for key, value in logs.items():
		if not is_wandb_scalar(value):
			continue
		if key.startswith("eval_"):
			converted[f"eval/{key[5:]}"] = value
		elif key in {"loss", "grad_norm", "learning_rate", "epoch", "runtime", "samples_per_second", "steps_per_second"}:
			converted[f"train/{key}"] = value
		else:
			converted[f"trainer/{key}"] = value
	return converted


def init_wandb_run(
	config: TrainConfig,
	run_name: str,
	data_stats: Dict[str, Any],
	train_jsonl_path: str,
	val_jsonl_path: str,
):
	if not WANDB_AVAILABLE:
		print("wandb 未安装，跳过手动 wandb 初始化。Trainer 仍会按配置尝试记录。")
		return None

	wandb_dir = os.environ.get("WANDB_DIR", os.path.join(config.output_dir, "wandb"))
	run = wandb.init(
		project=config.wandb_project,
		name=run_name,
		dir=wandb_dir,
		mode=config.wandb_mode,
		config={
			**config.to_dict(),
			"train_jsonl_path": train_jsonl_path,
			"val_jsonl_path": val_jsonl_path,
		},
		reinit="finish_previous",
	)
	define_wandb_metrics(run)
	run.summary["train_jsonl_path"] = train_jsonl_path
	run.summary["val_jsonl_path"] = val_jsonl_path
	for key, value in flatten_dict("data", data_stats).items():
		run.summary[key] = value
	log_wandb_data_stats(run, data_stats)
	return run


def build_wandb_prediction_table(prediction_rows: Sequence[Dict[str, Any]], limit: int):
	if not WANDB_AVAILABLE:
		return None
	table = wandb.Table(columns=["id", "prompt", "prediction", "reference", "image"])
	for row in list(prediction_rows)[:limit]:
		table.add_data(
			row.get("id"),
			row.get("prompt"),
			row.get("prediction"),
			row.get("reference"),
			json.dumps(row.get("image"), ensure_ascii=False),
		)
	return table


class WeightedPlanningTrainer(Trainer):
	def __init__(
		self,
		*args,
		tokenizer,
		coc_loss_weight: float,
		trajectory_loss_weight: float,
		**kwargs,
	):
		super().__init__(*args, **kwargs)
		self.tokenizer = tokenizer
		self.coc_loss_weight = coc_loss_weight
		self.trajectory_loss_weight = trajectory_loss_weight
		self.trajectory_token_ids = tokenizer.encode("trajectory:", add_special_tokens=False)

	@staticmethod
	def _find_subsequence(sequence: List[int], subsequence: List[int]) -> int:
		if not subsequence or len(sequence) < len(subsequence):
			return -1
		for start_idx in range(len(sequence) - len(subsequence) + 1):
			if sequence[start_idx : start_idx + len(subsequence)] == subsequence:
				return start_idx
		return -1

	def _build_loss_weights(self, labels: torch.Tensor) -> torch.Tensor:
		weights = torch.full(
			labels.shape,
			fill_value=self.trajectory_loss_weight,
			device=labels.device,
			dtype=torch.float32,
		)
		for row_idx in range(labels.shape[0]):
			row = labels[row_idx].tolist()
			trajectory_start = self._find_subsequence(row, self.trajectory_token_ids)
			if trajectory_start == -1:
				weights[row_idx, labels[row_idx] != IGNORE_INDEX] = 1.0
				continue
			valid_mask = labels[row_idx] != IGNORE_INDEX
			weights[row_idx, valid_mask] = self.trajectory_loss_weight
			weights[row_idx, :trajectory_start] = torch.where(
				valid_mask[:trajectory_start],
				torch.full_like(weights[row_idx, :trajectory_start], self.coc_loss_weight),
				weights[row_idx, :trajectory_start],
			)
		return weights

	def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
		labels = inputs["labels"]
		outputs = model(**inputs)
		logits = outputs.logits

		shift_logits = logits[..., :-1, :].contiguous()
		shift_labels = labels[..., 1:].contiguous()
		weights = self._build_loss_weights(shift_labels)

		loss_function = CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="none")
		token_loss = loss_function(
			shift_logits.view(-1, shift_logits.size(-1)),
			shift_labels.view(-1),
		).view_as(shift_labels)
		valid_mask = shift_labels.ne(IGNORE_INDEX)
		weighted_loss = (token_loss * weights * valid_mask).sum() / torch.clamp(
			(weights * valid_mask).sum(),
			min=1.0,
		)
		return (weighted_loss, outputs) if return_outputs else weighted_loss


def build_generation_inputs(record: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Any]]:
	images = record.get("image") or []
	if isinstance(images, str):
		images = [images]
	loaded_images = [load_image(image_path) for image_path in images]

	prompt = str(record["conversations"][0]["value"])
	content: List[Dict[str, Any]] = []
	image_index = 0
	for segment in re.split(r"(<image>)", prompt):
		if segment == "<image>":
			content.append({"type": "image", "image": loaded_images[image_index]})
			image_index += 1
		elif segment.strip():
			content.append({"type": "text", "text": segment.strip()})
	messages = [{"role": "user", "content": content}]
	return messages, loaded_images


@torch.inference_mode()
def generate_prediction(
	model,
	processor,
	record: Dict[str, Any],
	max_new_tokens: int,
) -> str:
	messages, images = build_generation_inputs(record)
	text = processor.apply_chat_template(
		messages,
		tokenize=False,
		add_generation_prompt=True,
	)
	inputs = processor(
		text=[text],
		images=images if images else None,
		return_tensors="pt",
	)
	device = next(model.parameters()).device
	for key, value in inputs.items():
		if hasattr(value, "to"):
			inputs[key] = value.to(device)
	outputs = model.generate(
		**inputs,
		max_new_tokens=max_new_tokens,
		do_sample=False,
		pad_token_id=processor.tokenizer.eos_token_id,
	)
	generated_ids = outputs[:, inputs["input_ids"].shape[1] :]
	return processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()


def run_generation_evaluation(
	model,
	processor,
	eval_jsonl_path: str,
	output_dir: str,
	expected_waypoint_count: int,
	max_samples: int,
	max_new_tokens: int,
	seed: int,
) -> Tuple[Dict[str, float], List[Dict[str, Any]], str, str]:
	eval_records = read_jsonl(eval_jsonl_path)
	if max_samples > 0 and len(eval_records) > max_samples:
		eval_records = random.Random(seed).sample(eval_records, max_samples)

	predictions: List[str] = []
	references: List[str] = []
	prediction_rows: List[Dict[str, Any]] = []
	for record in eval_records:
		prediction = generate_prediction(model, processor, record, max_new_tokens=max_new_tokens)
		reference = str(record["conversations"][1]["value"])
		predictions.append(prediction)
		references.append(reference)
		prediction_rows.append(
			{
				"id": record.get("id"),
				"image": record.get("image"),
				"prompt": record["conversations"][0]["value"],
				"prediction": prediction,
				"reference": reference,
			}
		)

	metrics = evaluate_prediction_pairs(
		predictions,
		references,
		expected_waypoint_count=expected_waypoint_count,
	)
	metrics = format_metrics(metrics)

	ensure_dir(output_dir)
	predictions_path = os.path.join(output_dir, "generation_eval_predictions.jsonl")
	metrics_path = os.path.join(output_dir, "generation_eval_metrics.json")
	write_jsonl(predictions_path, prediction_rows)
	with open(metrics_path, "w", encoding="utf-8") as file_obj:
		json.dump(metrics, file_obj, ensure_ascii=False, indent=2)
	return metrics, prediction_rows, predictions_path, metrics_path


class GenerationEvalCallback(TrainerCallback):
	def __init__(
		self,
		processor,
		eval_jsonl_path: str,
		output_dir: str,
		config: TrainConfig,
		wandb_run=None,
	):
		self.processor = processor
		self.eval_jsonl_path = eval_jsonl_path
		self.output_dir = output_dir
		self.config = config
		self.wandb_run = wandb_run
		self.last_logged_step = -1

	def on_evaluate(self, args, state, control, model=None, **kwargs):
		if not state.is_world_process_zero or model is None:
			return control
		if state.global_step == self.last_logged_step:
			return control

		step_output_dir = os.path.join(self.output_dir, f"step_{state.global_step}")
		metrics, prediction_rows, predictions_path, metrics_path = run_generation_evaluation(
			model=model,
			processor=self.processor,
			eval_jsonl_path=self.eval_jsonl_path,
			output_dir=step_output_dir,
			expected_waypoint_count=self.config.expected_waypoint_count,
			max_samples=self.config.generation_eval_max_samples,
			max_new_tokens=self.config.generation_max_new_tokens,
			seed=self.config.seed,
		)
		self.last_logged_step = state.global_step

		if self.wandb_run is not None:
			prefixed_metrics = {f"generation_eval/{key}": value for key, value in metrics.items()}
			log_wandb_metrics(self.wandb_run, prefixed_metrics, step=state.global_step)
			table = build_wandb_prediction_table(
				prediction_rows,
				limit=self.config.wandb_prediction_table_rows,
			)
			if table is not None:
				self.wandb_run.log(
					{"generation_eval/predictions": table},
					step=state.global_step,
				)
			artifact = wandb.Artifact(
				name=f"generation-eval-step-{state.global_step}",
				type="evaluation",
			)
			artifact.add_file(predictions_path)
			artifact.add_file(metrics_path)
			self.wandb_run.log_artifact(artifact)
		return control


class WandbLoggingCallback(TrainerCallback):
	def __init__(self, wandb_run=None):
		self.wandb_run = wandb_run

	def on_log(self, args, state, control, logs=None, **kwargs):
		if self.wandb_run is None or not state.is_world_process_zero or not logs:
			return control
		metrics = convert_trainer_logs_to_wandb(logs)
		log_wandb_metrics(self.wandb_run, metrics, step=state.global_step)
		return control

	def on_train_end(self, args, state, control, **kwargs):
		if self.wandb_run is None or not state.is_world_process_zero:
			return control
		if state.best_metric is not None:
			self.wandb_run.summary["train/best_metric"] = state.best_metric
		if state.best_model_checkpoint is not None:
			self.wandb_run.summary["train/best_model_checkpoint"] = state.best_model_checkpoint
		self.wandb_run.summary["train/global_step"] = state.global_step
		return control


def build_dataset(
	dataset_name: str,
	processor_path: str,
	annotation_path: str,
) -> QwenLazySupervisedDataset:
	return QwenLazySupervisedDataset(
		dataset_name=dataset_name,
		processor_path=processor_path,
		annotation_path_list=[annotation_path],
		data_root="",
		sampling_rate=1.0,
		git_cfg={"patch_size": 14, "temporal_patch_size": 2, "merge_size": 2},
	)


def train_and_evaluate(config: TrainConfig) -> Dict[str, Any]:
	set_seed(config.seed)
	ensure_dir(config.output_dir)
	if config.save_steps % config.eval_steps != 0:
		raise ValueError("save_steps 必须是 eval_steps 的整数倍，才能正确加载 best model")

	train_jsonl_path, val_jsonl_path, data_stats = prepare_cleaned_datasets(config)
	run_name = configure_wandb_env(config, train_jsonl_path)
	wandb_run = init_wandb_run(config, run_name, data_stats, train_jsonl_path, val_jsonl_path)

	print("=== 数据准备完成 ===")
	print(json.dumps(data_stats, ensure_ascii=False, indent=2))

	print("=== 加载模型和处理器 ===")
	processor = AutoProcessor.from_pretrained(
		config.model_path,
		trust_remote_code=True,
		padding_side="right",
	)
	model = AutoModelForImageTextToText.from_pretrained(
		config.model_path,
		dtype=torch.bfloat16,
		device_map="auto",
		trust_remote_code=True,
		attn_implementation=config.attn_implementation,
	)
	# 使用 gradient checkpointing 以降低训练显存占用。
	model.gradient_checkpointing_enable()
	model.enable_input_require_grads()
	model.config.use_cache = False

	train_dataset = build_dataset(config.dataset_name, config.model_path, train_jsonl_path)
	eval_dataset = build_dataset(config.dataset_name, config.model_path, val_jsonl_path)
	data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)
	total_train_batches = math.ceil(len(train_dataset) / config.per_device_train_batch_size)
	updates_per_epoch = math.ceil(total_train_batches / config.gradient_accumulation_steps)
	total_train_steps = max(1, updates_per_epoch * config.epochs)
	warmup_steps = max(1, int(total_train_steps * config.warmup_ratio))

	training_args = TrainingArguments(
		output_dir=config.output_dir,
		run_name=run_name,
		per_device_train_batch_size=config.per_device_train_batch_size,
		per_device_eval_batch_size=config.per_device_eval_batch_size,
		gradient_accumulation_steps=config.gradient_accumulation_steps,
		learning_rate=config.learning_rate,
		num_train_epochs=config.epochs,
		max_grad_norm=config.max_grad_norm,
		warmup_steps=warmup_steps,
		weight_decay=config.weight_decay,
		logging_steps=config.logging_steps,
		logging_strategy="steps",
		eval_strategy="steps",
		eval_steps=config.eval_steps,
		save_strategy="steps",
		save_steps=config.save_steps,
		save_total_limit=config.save_total_limit,
		load_best_model_at_end=True,
		metric_for_best_model="eval_loss",
		greater_is_better=False,
		fp16=False,
		bf16=config.bf16,
		remove_unused_columns=False,
		dataloader_num_workers=config.dataloader_num_workers,
		dataloader_pin_memory=True,
		lr_scheduler_type="cosine",
		optim="adamw_torch",
		report_to=[],
		seed=config.seed,
	)

	trainer = WeightedPlanningTrainer(
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=eval_dataset,
		data_collator=data_collator,
		tokenizer=processor.tokenizer,
		coc_loss_weight=config.coc_loss_weight,
		trajectory_loss_weight=config.trajectory_loss_weight,
	)
	trainer.add_callback(WandbLoggingCallback(wandb_run=wandb_run))
	trainer.add_callback(
		GenerationEvalCallback(
			processor=processor,
			eval_jsonl_path=val_jsonl_path,
			output_dir=os.path.join(config.output_dir, "evaluation"),
			config=config,
			wandb_run=wandb_run,
		)
	)

	print("=== 开始训练 ===")
	trainer.train()

	print("=== 运行生成式验证 ===")
	generation_metrics, prediction_rows, predictions_path, metrics_path = run_generation_evaluation(
		model=trainer.model,
		processor=processor,
		eval_jsonl_path=val_jsonl_path,
		output_dir=os.path.join(config.output_dir, "evaluation"),
		expected_waypoint_count=config.expected_waypoint_count,
		max_samples=config.generation_eval_max_samples,
		max_new_tokens=config.generation_max_new_tokens,
		seed=config.seed,
	)
	print(json.dumps(generation_metrics, ensure_ascii=False, indent=2))

	final_model_path = os.path.join(config.output_dir, "final_model")
	trainer.save_model(final_model_path)
	processor.save_pretrained(final_model_path)

	summary = {
		"train_jsonl_path": train_jsonl_path,
		"val_jsonl_path": val_jsonl_path,
		"final_model_path": final_model_path,
		"generation_metrics": generation_metrics,
		"config": config.to_dict(),
	}
	summary_path = os.path.join(config.output_dir, "run_summary.json")
	with open(summary_path, "w", encoding="utf-8") as file_obj:
		json.dump(summary, file_obj, ensure_ascii=False, indent=2)
	if wandb_run is not None:
		final_step = trainer.state.global_step
		wandb_run.summary["final_model_path"] = final_model_path
		for key, value in generation_metrics.items():
			wandb_run.summary[f"final_generation_eval/{key}"] = value
		log_wandb_metrics(
			wandb_run,
			{f"final_generation_eval/{key}": value for key, value in generation_metrics.items()},
			step=final_step,
		)
		table = build_wandb_prediction_table(prediction_rows, limit=config.wandb_prediction_table_rows)
		if table is not None:
			wandb_run.log({"final_generation_eval/predictions": table}, step=final_step)
		artifact = wandb.Artifact(name="training-records", type="run-records")
		artifact.add_file(summary_path)
		artifact.add_file(metrics_path)
		artifact.add_file(predictions_path)
		stats_path = os.path.join(config.cleaned_data_dir, "cleaning_stats.json")
		if os.path.exists(stats_path):
			artifact.add_file(stats_path)
		wandb_run.log_artifact(artifact)
		wandb_run.finish()
	print(f"训练完成，结果写入: {summary_path}")
	return summary


if __name__ == "__main__":
	train_and_evaluate(TrainConfig())
