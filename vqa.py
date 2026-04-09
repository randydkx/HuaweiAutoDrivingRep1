
import copy
import importlib.util
import inspect
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

# ===========================================================================
# 路径 & 模块加载
# ===========================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_SFT_DIR = PROJECT_ROOT / "qwen_sft"
if str(QWEN_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN_SFT_DIR))


def load_qwen_dataset_components() -> Any:
    module_path = QWEN_SFT_DIR / "qwen_dataset.py"
    spec = importlib.util.spec_from_file_location("qwen_dataset_local", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load qwen_dataset.py from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


QWEN_DATASET_MODULE = load_qwen_dataset_components()
DataCollatorForSupervisedDataset = QWEN_DATASET_MODULE.DataCollatorForSupervisedDataset
QwenLazySupervisedDataset = QWEN_DATASET_MODULE.QwenLazySupervisedDataset
build_qwen_messages = QWEN_DATASET_MODULE._build_messages
smart_truncate_conversations = getattr(QWEN_DATASET_MODULE, "_smart_truncate_conversations", None)

MAX_WANDB_EVAL_GENERATIONS = 10
DEFAULT_EVAL_GENERATION_MAX_NEW_TOKENS = 256


# ===========================================================================
# 配置
# ===========================================================================

@dataclass
class TrainConfig:
    model_path: str = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
    train_jsonl_path: str = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.singleturn_sft.jsonl"
    output_dir: str = "/cache/output/vqa_qwen"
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
    ddp_find_unused_parameters: bool = False
    data_root: str = ""
    sampling_rate: float = 1.0
    deepspeed_config: str = ""
    freeze_vision: bool = False
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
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
    git_cfg: Dict[str, int] = field(
        default_factory=lambda: {
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
        }
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ===========================================================================
# 分布式工具函数
# ===========================================================================

def is_dist_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    if is_dist_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", 0))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def get_world_size() -> int:
    if is_dist_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", 1))


def is_rank_zero() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist_initialized():
        dist.barrier()


def get_npu_device_count() -> int:
    if hasattr(torch, "npu") and torch.npu.is_available():
        return int(torch.npu.device_count())
    return 0


def get_visible_device_summary() -> str:
    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible_devices:
        return visible_devices
    device_count = get_npu_device_count()
    if device_count <= 0:
        return "<none>"
    return ",".join(str(i) for i in range(device_count))


def parse_bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def setup_runtime_device(local_rank: int) -> torch.device:
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def should_enable_fsdp(config: TrainConfig) -> bool:
    return config.tuner_type == "full" and config.use_fsdp and get_world_size() > 1 and not bool(config.deepspeed_config)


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


def report_output_dir_capacity(config: TrainConfig) -> None:
    target_dir = Path(config.output_dir)
    probe_dir = target_dir if target_dir.exists() else target_dir.parent
    probe_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(probe_dir)
    free_gib = usage.free / (1024 ** 3)

    if is_rank_zero():
        print(f"=== 输出目录: {target_dir} | 剩余空间: {free_gib:.1f} GiB ===")

    if usage.free <= 0:
        raise RuntimeError(
            f"Output filesystem is full for {target_dir}. "
            "Please switch OUTPUT_DIR to a path on /cache or free disk space first."
        )


def configure_fsdp_environment(config: TrainConfig) -> None:
    if not should_enable_fsdp(config):
        return
    os.environ["FSDP_STATE_DICT_TYPE"] = config.fsdp_state_dict_type.upper()


def maybe_merge_final_fsdp_weights(config: TrainConfig, final_model_path: str) -> None:
    if not should_enable_fsdp(config):
        return
    if config.fsdp_state_dict_type.upper() != "SHARDED_STATE_DICT":
        return
    if not config.merge_final_fsdp_weights or not is_rank_zero():
        return

    shard_dir = Path(final_model_path) / "pytorch_model_fsdp_0"
    if not shard_dir.exists():
        print(f"=== 跳过 FSDP 权重合并：未找到分片目录 {shard_dir} ===")
        return

    from accelerate.utils.fsdp_utils import merge_fsdp_weights

    print(f"=== 开始合并 FSDP 分片权重: {shard_dir} -> {final_model_path} ===")
    merge_fsdp_weights(str(shard_dir), final_model_path, safe_serialization=True, remove_checkpoint_dir=False)
    print(f"=== FSDP 分片权重合并完成: {final_model_path} ===")


# ===========================================================================
# JSONL 读写
# ===========================================================================

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def wait_for_file(path: str, timeout_seconds: int = 300) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for file: {path}")


# ===========================================================================
# 数据集切分
# ===========================================================================

def split_train_eval_jsonl(
    train_jsonl_path: str,
    output_dir: str,
    eval_ratio: float,
    seed: int,
) -> Tuple[str, str]:
    dataset_name = Path(train_jsonl_path).stem
    train_split_path = os.path.join(output_dir, f"{dataset_name}.train.jsonl")
    eval_split_path = os.path.join(output_dir, f"{dataset_name}.eval.jsonl")

    records = read_jsonl(train_jsonl_path)
    if len(records) < 2:
        raise ValueError("At least 2 samples are required to create a train/eval split.")

    shuffled = [copy.deepcopy(r) for r in records]
    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(len(shuffled), generator=rng).tolist()
    shuffled = [shuffled[i] for i in perm]

    eval_count = max(1, min(int(len(shuffled) * eval_ratio), len(shuffled) - 1))
    write_jsonl(eval_split_path, shuffled[:eval_count])
    write_jsonl(train_split_path, shuffled[eval_count:])

    print(
        f"=== 数据集切分完成: train={len(shuffled) - eval_count}, "
        f"eval={eval_count}, eval_ratio={eval_ratio:.2f} ==="
    )
    return train_split_path, eval_split_path


def split_train_eval_jsonl_distributed(
    train_jsonl_path: str,
    output_dir: str,
    eval_ratio: float,
    seed: int,
) -> Tuple[str, str]:
    """rank 0 写文件 → barrier → 其余 rank 读文件，避免竞态写入"""
    dataset_name = Path(train_jsonl_path).stem
    train_split_path = os.path.join(output_dir, f"{dataset_name}.train.jsonl")
    eval_split_path = os.path.join(output_dir, f"{dataset_name}.eval.jsonl")

    if is_rank_zero():
        split_train_eval_jsonl(train_jsonl_path, output_dir, eval_ratio, seed)

    barrier()

    if not is_rank_zero():
        wait_for_file(train_split_path)
        wait_for_file(eval_split_path)

    return train_split_path, eval_split_path


# ===========================================================================
# W&B
# ===========================================================================

def configure_wandb(
    output_dir: str,
    train_jsonl_path: str,
    batch_size: int,
    epochs: int,
    lr: float,
) -> str:
    dataset_name = os.path.splitext(os.path.basename(train_jsonl_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lr_str = f"{lr:.0e}".replace("+", "")
    run_name = f"qwen2_5vl_sft_{dataset_name}_bs{batch_size}_ep{epochs}_lr{lr_str}_{timestamp}"

    wandb_dir = os.path.join(output_dir, "wandb")
    os.makedirs(os.path.join(wandb_dir, ".cache"), exist_ok=True)

    os.environ.setdefault("WANDB_MODE", "online")
    os.environ.setdefault("WANDB_PROJECT", "qwen2.5VL_SFT")
    os.environ.setdefault("WANDB_NAME", run_name)
    os.environ.setdefault("WANDB_DIR", wandb_dir)
    os.environ.setdefault("WANDB_CACHE_DIR", os.path.join(wandb_dir, ".cache"))

    print(
        f"=== W&B: mode={os.environ['WANDB_MODE']}, "
        f"project={os.environ['WANDB_PROJECT']}, "
        f"run={os.environ['WANDB_NAME']} ==="
    )
    return os.environ["WANDB_NAME"]


def _build_run_name(config: TrainConfig) -> str:
    dataset_name = os.path.splitext(os.path.basename(config.train_jsonl_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lr_str = f"{config.learning_rate:.0e}".replace("+", "")
    return (
        f"qwen2_5vl_sft_{dataset_name}_bs{config.per_device_train_batch_size}"
        f"_ep{config.epochs}_lr{lr_str}_{timestamp}"
    )


# ===========================================================================
# TrainingArguments
# ===========================================================================

def build_training_arguments(config: TrainConfig, run_name: str) -> TrainingArguments:
    kwargs: Dict[str, Any] = {
        "output_dir": config.output_dir,
        "run_name": run_name,
        "logging_dir": os.path.join(config.output_dir, "logs"),
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.epochs,
        "max_grad_norm": config.max_grad_norm,
        "warmup_ratio": config.warmup_ratio,
        "weight_decay": config.weight_decay,
        "logging_steps": config.logging_steps,
        "eval_steps": config.eval_steps,
        "save_steps": config.save_steps,
        "save_total_limit": config.save_total_limit,
        "save_only_model": config.save_only_model,
        "fp16": False,
        "bf16": config.bf16,
        "remove_unused_columns": False,
        "dataloader_num_workers": config.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "lr_scheduler_type": "cosine",
        "optim": config.optim,
        "report_to": config.report_to,
        "seed": config.seed,
        "ddp_find_unused_parameters": config.ddp_find_unused_parameters,
        "do_eval": True,
        "local_rank": get_local_rank(),
    }

    # DeepSpeed
    if config.deepspeed_config and os.path.isfile(config.deepspeed_config):
        kwargs["deepspeed"] = config.deepspeed_config

    if should_enable_fsdp(config):
        kwargs["fsdp"] = f"{config.fsdp_mode} auto_wrap"
        kwargs["fsdp_config"] = {
            "transformer_layer_cls_to_wrap": list(config.fsdp_transformer_layer_cls_to_wrap),
            "backward_prefetch": config.fsdp_backward_prefetch,
            "forward_prefetch": config.fsdp_forward_prefetch,
            "limit_all_gathers": config.fsdp_limit_all_gathers,
            "use_orig_params": config.fsdp_use_orig_params,
            "cpu_ram_efficient_loading": config.fsdp_cpu_ram_efficient_loading,
            "sync_module_states": config.fsdp_sync_module_states,
            "activation_checkpointing": config.fsdp_activation_checkpointing,
        }

    sig = inspect.signature(TrainingArguments.__init__).parameters
    kwargs["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
    if "save_strategy" in sig:
        kwargs["save_strategy"] = config.save_strategy
    if config.max_steps > 0:
        kwargs["max_steps"] = config.max_steps
    if "save_only_model" not in sig:
        kwargs.pop("save_only_model", None)

    return TrainingArguments(**kwargs)


# ===========================================================================
# 评估辅助
# ===========================================================================

def build_limited_eval_dataset(eval_dataset: Any, max_examples: int) -> Any:
    if max_examples <= 0 or max_examples >= len(eval_dataset):
        return eval_dataset
    return Subset(eval_dataset, range(max_examples))


def get_reference_answer(conversations: List[Dict[str, str]]) -> str:
    for turn in reversed(conversations):
        if turn.get("from") == "gpt":
            return turn.get("value", "")
    return ""


def get_last_human_prompt(conversations: List[Dict[str, str]]) -> str:
    for turn in reversed(conversations):
        if turn.get("from") == "human":
            return turn.get("value", "")
    return ""


def prepare_generation_source(
    sample: Dict[str, Any], eval_dataset: Any
) -> Tuple[Dict[str, Any], str, str]:
    prepared = copy.deepcopy(sample)
    if smart_truncate_conversations is not None:
        prepared = smart_truncate_conversations(
            prepared,
            max_turns=eval_dataset.max_turns,
            max_tokens=eval_dataset.max_tokens,
            random_sampling=eval_dataset.random_turn_sampling,
        )
    convs = copy.deepcopy(prepared.get("conversations", []))
    reference = get_reference_answer(convs)
    if convs and convs[-1].get("from") == "gpt":
        convs.pop()
    src = copy.deepcopy(prepared)
    src["conversations"] = convs
    return src, get_last_human_prompt(convs), reference


def save_evaluation_outputs(
    evaluation_dir: Path,
    evaluation_name: str,
    metrics: Dict[str, Any],
    generations: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = evaluation_dir / f"{evaluation_name}_metrics.json"
    generations_path = evaluation_dir / f"{evaluation_name}_generations.jsonl"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_jsonl(str(generations_path), generations)
    return metrics_path, generations_path


def maybe_get_wandb() -> Optional[Any]:
    try:
        import wandb
        return wandb
    except ImportError:
        return None


def freeze_parameters(module: Optional[torch.nn.Module]) -> None:
    if module is None:
        return
    for parameter in module.parameters():
        parameter.requires_grad = False


def maybe_freeze_vision_tower(model: torch.nn.Module, freeze_vision: bool) -> None:
    if not freeze_vision:
        return

    candidate_modules = []
    if hasattr(model, "visual"):
        candidate_modules.append(model.visual)
    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "visual"):
        candidate_modules.append(inner_model.visual)

    seen = set()
    for module in candidate_modules:
        module_id = id(module)
        if module_id in seen:
            continue
        seen.add(module_id)
        freeze_parameters(module)


def build_lora_model(model: torch.nn.Module, config: TrainConfig) -> torch.nn.Module:
    if config.tuner_type != "lora":
        return model

    from peft import LoraConfig, TaskType, get_peft_model

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=list(config.lora_target_modules),
    )
    return get_peft_model(model, peft_config)


def log_trainable_parameter_summary(model: torch.nn.Module) -> None:
    trainable_params = 0
    total_params = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total_params += count
        if parameter.requires_grad:
            trainable_params += count

    ratio = 100.0 * trainable_params / max(total_params, 1)
    print(
        f"=== Trainable parameters: {trainable_params:,} / {total_params:,} "
        f"({ratio:.4f}%) ==="
    )


# ===========================================================================
# 自定义 Trainer
# ===========================================================================

class EvaluationLoggingTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        processor: Any,
        eval_examples: List[Dict[str, Any]],
        eval_source_dataset: Any,
        evaluation_output_dir: Path,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.processor = processor
        self.eval_examples = [copy.deepcopy(e) for e in eval_examples]
        self.eval_source_dataset = eval_source_dataset
        self.evaluation_output_dir = evaluation_output_dir
        self.evaluation_run_index = 0

    def evaluate(
        self,
        eval_dataset: Optional[Any] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        metrics = super().evaluate(
            eval_dataset=eval_dataset,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )
        # 生成式评估只在 rank 0 执行，避免多卡冲突
        if is_rank_zero():
            self._run_generation_evaluation(metrics, metric_key_prefix)
        return metrics

    def _run_generation_evaluation(
        self, metrics: Dict[str, float], metric_key_prefix: str
    ) -> None:
        self.evaluation_run_index += 1
        name = f"eval_{self.evaluation_run_index:04d}_step_{self.state.global_step}"
        generations = self._generate_eval_examples()

        payload: Dict[str, Any] = {
            "evaluation_name": name,
            "global_step": int(self.state.global_step),
            "generated_examples": len(generations),
        }
        payload.update(
            {k: float(v) if isinstance(v, (int, float)) else v for k, v in metrics.items()}
        )

        mp, gp = save_evaluation_outputs(self.evaluation_output_dir, name, payload, generations)
        print(f"=== 评估结果已保存: metrics={mp}, generations={gp} ===")
        self._log_to_wandb(metrics, generations, metric_key_prefix)

    def _generate_eval_examples(self) -> List[Dict[str, Any]]:
        if not self.eval_examples:
            return []

        model = self.accelerator.unwrap_model(self.model)
        was_training = model.training
        model.eval()

        results: List[Dict[str, Any]] = []
        for example in self.eval_examples:
            src, human_prompt, reference = prepare_generation_source(
                example, self.eval_source_dataset
            )
            inputs = self._prepare_generation_inputs(src)
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=DEFAULT_EVAL_GENERATION_MAX_NEW_TOKENS,
                    do_sample=False,
                )
            prompt_len = inputs["input_ids"].shape[-1]
            text = self.processor.tokenizer.decode(
                generated_ids[0, prompt_len:], skip_special_tokens=True
            ).strip()
            results.append(
                {
                    "id": example.get("id"),
                    "global_step": int(self.state.global_step),
                    "human_prompt": human_prompt,
                    "reference_answer": reference,
                    "generated_answer": text,
                    "image": example.get("image"),
                    "video": example.get("video"),
                }
            )

        if was_training:
            model.train()
        return results

    def _prepare_generation_inputs(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        messages = build_qwen_messages(sample, sample.get("data_path", ""))
        prepared = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            video_fps=2,
            video_max_frames=self.eval_source_dataset.video_max_frames,
        )
        keep_keys = {
            "input_ids", "attention_mask",
            "pixel_values", "image_grid_thw",
            "pixel_values_videos", "video_grid_thw",
        }
        return self._prepare_inputs({k: v for k, v in prepared.items() if k in keep_keys})

    def _log_to_wandb(
        self,
        metrics: Dict[str, float],
        generations: List[Dict[str, Any]],
        metric_key_prefix: str,
    ) -> None:
        wandb = maybe_get_wandb()
        if wandb is None or wandb.run is None:
            return

        payload: Dict[str, Any] = {}
        loss_key = f"{metric_key_prefix}_loss"
        if loss_key in metrics:
            payload[loss_key] = float(metrics[loss_key])

        table = wandb.Table(
            columns=["id", "human_prompt", "reference_answer", "generated_answer"]
        )
        for g in generations[:MAX_WANDB_EVAL_GENERATIONS]:
            table.add_data(
                g.get("id", ""),
                g.get("human_prompt", ""),
                g.get("reference_answer", ""),
                g.get("generated_answer", ""),
            )
        payload[f"{metric_key_prefix}/generations"] = table
        wandb.run.log(payload, step=int(self.state.global_step))


# ===========================================================================
# 主训练流程
# ===========================================================================

def train_qwen_vl(config: TrainConfig) -> None:
    patch_conv3d()
    report_output_dir_capacity(config)
    configure_fsdp_environment(config)

    # ── 1. 创建输出目录（rank 0）──────────────────────────────────────────
    if is_rank_zero():
        os.makedirs(config.output_dir, exist_ok=True)
    barrier()

    evaluation_output_dir = Path(config.output_dir) / "evaluation"

    # ── 2. W&B（只有 rank 0 上报）────────────────────────────────────────
    if is_rank_zero():
        run_name = configure_wandb(
            output_dir=config.output_dir,
            train_jsonl_path=config.train_jsonl_path,
            batch_size=config.per_device_train_batch_size,
            epochs=config.epochs,
            lr=config.learning_rate,
        )
    else:
        os.environ["WANDB_MODE"] = "disabled"
        run_name = _build_run_name(config)

    # ── 3. 数据切分（rank 0 写 → barrier → 其余 rank 读）─────────────────
    train_split_path, eval_split_path = split_train_eval_jsonl_distributed(
        train_jsonl_path=config.train_jsonl_path,
        output_dir=config.output_dir,
        eval_ratio=config.eval_ratio,
        seed=config.seed,
    )

    if is_rank_zero():
        print(
            f"=== 分布式信息: world_size={get_world_size()}, "
            f"rank={get_rank()}, local_rank={get_local_rank()} ==="
        )
        print(f"=== 可见 NPU: {get_visible_device_summary()} ({get_npu_device_count()} 张) ===")

    # ── 4. 加载 Processor ─────────────────────────────────────────────────
    processor = AutoProcessor.from_pretrained(
        config.model_path,
        trust_remote_code=True,
        padding_side="right",
        use_fast=False,
    )

    # ── 5. 加载模型（关键：每个进程直接加载到自己的卡，不堆在 NPU 0）──────
    local_rank = get_local_rank()
    device = setup_runtime_device(local_rank)

    model_kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16 if config.bf16 else torch.float32,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if config.attn_implementation:
        model_kwargs["attn_implementation"] = config.attn_implementation

    use_deepspeed = bool(config.deepspeed_config and os.path.isfile(config.deepspeed_config))
    use_fsdp = should_enable_fsdp(config)

    if use_deepspeed:
        # DeepSpeed 模式：先加载到 CPU，DeepSpeed Engine 自行分发到各卡
        if is_rank_zero():
            print("=== 模型加载模式: DeepSpeed ZeRO-2（CPU → 各卡）===")
    elif use_fsdp:
        if is_rank_zero():
            print(f"=== 模型加载模式: 原生 FSDP（{config.fsdp_mode}，CPU → 分片到 {get_world_size()} 卡）===")
    else:
        # 纯 DDP 模式：先加载，再显式放到当前进程绑定设备
        if is_rank_zero():
            print(f"=== 模型加载模式: 纯 DDP（每进程 → {device}）===")

    model = AutoModelForImageTextToText.from_pretrained(config.model_path, **model_kwargs)
    if not use_deepspeed and not use_fsdp:
        model.to(device)

    maybe_freeze_vision_tower(model, config.freeze_vision)
    model = build_lora_model(model, config)

    # gradient checkpointing + 关闭 use_cache
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if is_rank_zero():
        print("=== 模型加载完成 ===")
        log_trainable_parameter_summary(model)

    # ── 6. 构建数据集 ──────────────────────────────────────────────────────
    train_dataset = QwenLazySupervisedDataset(
        dataset_name=config.dataset_name,
        processor_path=config.model_path,
        annotation_path_list=[train_split_path],
        data_root=config.data_root,
        sampling_rate=config.sampling_rate,
        git_cfg=config.git_cfg,
    )
    eval_dataset_full = QwenLazySupervisedDataset(
        dataset_name=f"{config.dataset_name}_eval",
        processor_path=config.model_path,
        annotation_path_list=[eval_split_path],
        data_root=config.data_root,
        sampling_rate=1.0,
        git_cfg=config.git_cfg,
    )
    eval_dataset = build_limited_eval_dataset(eval_dataset_full, config.max_evaluation_examples)

    # 提取原始 dict，用于生成式评估（只在 rank 0 用到）
    if isinstance(eval_dataset, Subset):
        source_dataset = eval_dataset.dataset
        eval_examples = [
            copy.deepcopy(source_dataset.list_data_dict[i])
            for i in range(len(eval_dataset))
        ]
    else:
        source_dataset = eval_dataset
        eval_examples = [
            copy.deepcopy(e)
            for e in eval_dataset.list_data_dict[: config.max_evaluation_examples]
        ]

    data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)

    if is_rank_zero():
        world = get_world_size()
        eff_bs = config.per_device_train_batch_size * world * config.gradient_accumulation_steps
        print(f"=== Effective batch size: {config.per_device_train_batch_size} × {world} × {config.gradient_accumulation_steps} = {eff_bs} ===")
        print(f"=== 训练集: {len(train_dataset)} 条 | 验证集: {len(eval_dataset)} 条 | 生成评估: {len(eval_examples)} 条 ===")
        if use_deepspeed:
            print(f"=== DeepSpeed: 开启 ({config.deepspeed_config}) ===")
        elif use_fsdp:
            print(f"=== FSDP: 开启 ({config.fsdp_mode}) ===")
        else:
            print("=== FSDP/DeepSpeed: 关闭（纯 DDP） ===")

    # ── 7. 构建 Trainer ────────────────────────────────────────────────────
    trainer = EvaluationLoggingTrainer(
        model=model,
        args=build_training_arguments(config=config, run_name=run_name),
        processor=processor,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        eval_examples=eval_examples,
        eval_source_dataset=source_dataset,
        evaluation_output_dir=evaluation_output_dir,
    )

    # ── 8. 训练 ────────────────────────────────────────────────────────────
    if is_rank_zero():
        print("=" * 60)
        print("=== 开始训练 ===")
        print("=" * 60)
    trainer.train()

    # ── 9. 最终评估 ────────────────────────────────────────────────────────
    if is_rank_zero():
        print("=== 开始最终评估 ===")
    final_metrics = trainer.evaluate(eval_dataset=eval_dataset)
    if is_rank_zero():
        print(f"=== 最终评估结果: {final_metrics} ===")

    # ── 10. 保存模型（rank 0）─────────────────────────────────────────────
    final_model_path = os.path.join(config.output_dir, "final_model")
    if use_fsdp:
        trainer.save_model(final_model_path)
        barrier()
        if is_rank_zero():
            processor.save_pretrained(final_model_path)
            maybe_merge_final_fsdp_weights(config, final_model_path)
            print(f"=== 训练完成！模型保存至: {final_model_path} ===")
    elif is_rank_zero():
        trainer.save_model(final_model_path)
        processor.save_pretrained(final_model_path)
        print(f"=== 训练完成！模型保存至: {final_model_path} ===")


# ===========================================================================
# 入口
# ===========================================================================

def main() -> None:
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
        confi