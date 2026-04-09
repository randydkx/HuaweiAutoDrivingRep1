import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_SFT_DIR = PROJECT_ROOT / "qwen_sft"
if str(QWEN_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN_SFT_DIR))


def load_qwen_dataset_components() -> Tuple[Any, Any]:
    module_path = QWEN_SFT_DIR / "qwen_dataset.py"
    spec = importlib.util.spec_from_file_location("qwen_dataset_local", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load qwen_dataset.py from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DataCollatorForSupervisedDataset, module.QwenLazySupervisedDataset


DataCollatorForSupervisedDataset, QwenLazySupervisedDataset = load_qwen_dataset_components()

# ===================== 配置定义 =====================
@dataclass
class TrainConfig:
    # 路径相关
    model_path: str = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
    train_jsonl_path: str = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.jsonl"
    output_dir: str = "/home/ma-user/work/qwen_VQA/output"
    
    # 训练超参
    per_device_train_batch_size: int = 4          # 单卡 batch size，八卡总 batch = 4*8=32
    gradient_accumulation_steps: int = 4          # 梯度累积步数，全局有效 batch = 32*4=128
    epochs: int = 3
    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 0.1
    dataloader_num_workers: int = 4               # 每卡数据加载进程数，八卡建议适度增加
    logging_steps: int = 10
    save_steps: int = 1000
    save_total_limit: int = 1
    bf16: bool = True
    attn_implementation: str = "flash_attention_2"  # 使用 Flash Attention 2 加速
    optim: str = "adamw_torch"
    seed: int = 42
    ddp_find_unused_parameters: bool = False

    # 数据集相关（原 QwenLazySupervisedDataset 需要）
    dataset_name: str = "navsim_recogdrive_vqa"
    data_root: str = ""
    sampling_rate: float = 1.0
    git_cfg: Dict[str, int] = field(default_factory=lambda: {
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
    })

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ===================== 数据预处理 =====================
DEFAULT_IMAGE_TOKEN = "</td>"


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_first_image(record: Dict[str, Any]) -> str:
    image_value = record.get("image") or []
    if isinstance(image_value, str):
        return image_value
    if isinstance(image_value, list) and image_value:
        return str(image_value[0])
    return ""


def ensure_image_token(prompt: str) -> str:
    prompt = prompt.strip()
    if DEFAULT_IMAGE_TOKEN in prompt:
        return prompt
    if not prompt:
        return DEFAULT_IMAGE_TOKEN
    return f"{DEFAULT_IMAGE_TOKEN}\n{prompt}"


def normalize_single_turn_record(record: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    normalized = copy.deepcopy(record)
    image_path = get_first_image(normalized)
    if not image_path:
        raise ValueError(f"Sample {record.get('id', '<unknown>')} does not contain a valid image path.")
    normalized["image"] = [image_path]
    conversations = normalized.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise ValueError(f"Sample {record.get('id', '<unknown>')} has invalid conversations.")
    inserted = False
    for turn in conversations:
        if str(turn.get("from", "")).strip() != "human":
            continue
        original = str(turn.get("value", ""))
        updated = ensure_image_token(original)
        if updated != original.strip():
            inserted = True
        turn["value"] = updated
    return normalized, inserted


def prepare_train_jsonl(train_jsonl_path: str, output_dir: str) -> str:
    raw_records = read_jsonl(train_jsonl_path)
    normalized_records = []
    inserted_count = 0
    for rec in raw_records:
        norm, inserted = normalize_single_turn_record(rec)
        normalized_records.append(norm)
        if inserted:
            inserted_count += 1
    out_path = os.path.join(output_dir, f"{Path(train_jsonl_path).stem}.singleturn_sft.jsonl")
    write_jsonl(out_path, normalized_records)
    print(f"Prepared {len(normalized_records)} single-turn samples; inserted {DEFAULT_IMAGE_TOKEN} into {inserted_count} samples.")
    print(f"Prepared training data written to: {out_path}")
    return out_path


def get_distributed_rank() -> int:
    return int(os.environ.get("RANK", 0))


def wait_for_prepared_file(path: str, timeout_seconds: int = 1800) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for prepared training data: {path}")


def prepare_train_jsonl_distributed(train_jsonl_path: str, output_dir: str) -> str:
    out_path = os.path.join(output_dir, f"{Path(train_jsonl_path).stem}.singleturn_sft.jsonl")
    rank = get_distributed_rank()
    if rank == 0:
        return prepare_train_jsonl(train_jsonl_path=train_jsonl_path, output_dir=output_dir)
    wait_for_prepared_file(out_path)
    print(f"Rank {rank} detected prepared training data: {out_path}")
    return out_path


# ===================== 主训练函数 =====================
def train_qwen_vl(config: TrainConfig, local_rank: int = -1) -> None:
    # 1. 分布式初始化（确保环境变量正确）
    if local_rank != -1 and dist.is_available() and not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.set_device(local_rank)

    os.makedirs(config.output_dir, exist_ok=True)

    # 2. 准备数据（仅 rank0 处理，其他等待）
    train_jsonl_path = prepare_train_jsonl_distributed(
        train_jsonl_path=config.train_jsonl_path,
        output_dir=config.output_dir,
    )

    # 3. 加载 processor 和 model
    if dist.get_rank() == 0:
        print("=== Loading processor and model ===")
    processor = AutoProcessor.from_pretrained(
        config.model_path,
        trust_remote_code=True,
        padding_side="right",
    )
    model_kwargs = {
        "torch_dtype": torch.bfloat16 if config.bf16 else torch.float32,
        "trust_remote_code": True,
    }
    if config.attn_implementation:
        model_kwargs["attn_implementation"] = config.attn_implementation

    model = AutoModelForImageTextToText.from_pretrained(
        config.model_path,
        **model_kwargs,
    )
    # 启用梯度检查点以节省显存
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # 4. 数据集
    train_dataset = QwenLazySupervisedDataset(
        dataset_name=config.dataset_name,
        processor_path=config.model_path,
        annotation_path_list=[train_jsonl_path],
        data_root=config.data_root,
        sampling_rate=config.sampling_rate,
        git_cfg=config.git_cfg,
    )
    data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)

    # 5. TrainingArguments
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        logging_dir=os.path.join(config.output_dir, "logs"),
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.epochs,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        bf16=config.bf16,
        ddp_find_unused_parameters=config.ddp_find_unused_parameters,
        remove_unused_columns=False,
        dataloader_num_workers=config.dataloader_num_workers,
        optim=config.optim,
        report_to="none",
        seed=config.seed,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        local_rank=local_rank,   # 显式传递 local_rank
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    if dist.get_rank() == 0:
        print("=== Start training ===")
    trainer.train()

    # 保存最终模型（仅 rank0 保存，避免冲突）
    if dist.get_rank() == 0:
        final_model_path = os.path.join(config.output_dir, "final_model")
        trainer.save_model(final_model_path)
        processor.save_pretrained(final_model_path)
        print(f"Training finished. Model saved to: {final_model_path}")

    # 分布式清理
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    # 解析命令行参数（可选：支持覆盖 config 字段）
    parser = argparse.ArgumentParser(description="Train Qwen2.5-VL on 8 GPUs using TrainConfig.")
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int, default=-1,
                        help="Local rank passed by torchrun")
    # 也可以支持传入 config.json 覆盖，这里简化：直接使用 TrainConfig 默认值
    args, unknown = parser.parse_known_args()

    # 实例化配置（可根据需要从文件加载，这里用默认）
    config = TrainConfig()

    # 可选：从环境变量或命令行覆盖关键路径
    if os.environ.get("TRAIN_JSONL_PATH"):
        config.train_jsonl_path = os.environ["TRAIN_JSONL_PATH"]
    if os.environ.get("OUTPUT_DIR"):
        config.output_dir = os.environ["OUTPUT_DIR"]

    train_qwen_vl(config, local_rank=args.local_rank)


if __name__ == "__main__":
    main()