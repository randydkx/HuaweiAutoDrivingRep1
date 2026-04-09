import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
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


DEFAULT_MODEL_PATH = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_TRAIN_JSONL_PATH = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.jsonl"
DEFAULT_OUTPUT_DIR = "/home/ma-user/work/qwen_VQA/output"
DEFAULT_IMAGE_TOKEN = "<image>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen2.5-VL on single-turn VQA data.")
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int, default=-1)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--train-jsonl-path", default=DEFAULT_TRAIN_JSONL_PATH)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--dataloader-num-workers", type=int, default=1)
    parser.add_argument("--attn-implementation", default=None)
    return parser.parse_args()


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as file_obj:
        for record in records:
            file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")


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

    inserted_image_token = False
    for turn in conversations:
        if str(turn.get("from", "")).strip() != "human":
            continue
        original_value = str(turn.get("value", ""))
        updated_value = ensure_image_token(original_value)
        if updated_value != original_value.strip():
            inserted_image_token = True
        turn["value"] = updated_value

    return normalized, inserted_image_token


def prepare_train_jsonl(train_jsonl_path: str, output_dir: str) -> str:
    raw_records = read_jsonl(train_jsonl_path)
    normalized_records: List[Dict[str, Any]] = []
    inserted_count = 0

    for record in raw_records:
        normalized_record, inserted_image_token = normalize_single_turn_record(record)
        normalized_records.append(normalized_record)
        if inserted_image_token:
            inserted_count += 1

    converted_jsonl_path = os.path.join(
        output_dir,
        f"{Path(train_jsonl_path).stem}.singleturn_sft.jsonl",
    )
    write_jsonl(converted_jsonl_path, normalized_records)
    print(
        f"Prepared {len(normalized_records)} single-turn samples; "
        f"inserted {DEFAULT_IMAGE_TOKEN} into {inserted_count} samples."
    )
    print(f"Prepared training data written to: {converted_jsonl_path}")
    return converted_jsonl_path


def get_distributed_rank() -> int:
    rank = os.environ.get("RANK")
    if rank is None:
        return 0
    return int(rank)


def wait_for_prepared_file(path: str, timeout_seconds: int = 1800) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for prepared training data: {path}")


def prepare_train_jsonl_distributed(train_jsonl_path: str, output_dir: str) -> str:
    converted_jsonl_path = os.path.join(
        output_dir,
        f"{Path(train_jsonl_path).stem}.singleturn_sft.jsonl",
    )
    rank = get_distributed_rank()
    if rank == 0:
        return prepare_train_jsonl(train_jsonl_path=train_jsonl_path, output_dir=output_dir)

    wait_for_prepared_file(converted_jsonl_path)
    print(f"Rank {rank} detected prepared training data: {converted_jsonl_path}")
    return converted_jsonl_path


def train_qwen_vl(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    train_jsonl_path = prepare_train_jsonl_distributed(
        train_jsonl_path=args.train_jsonl_path,
        output_dir=args.output_dir,
    )

    print("=== Loading processor and model ===")
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        padding_side="right",
    )

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        **model_kwargs,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    train_dataset = QwenLazySupervisedDataset(
        dataset_name="navsim_recogdrive_vqa",
        processor_path=args.model_path,
        annotation_path_list=[train_jsonl_path],
        data_root="",
        sampling_rate=1.0,
        git_cfg={
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
        },
    )
    data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=os.path.join(args.output_dir, "logs"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=1,
        bf16=True,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        optim="adamw_torch",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    print("=== Start training ===")
    trainer.train()

    final_model_path = os.path.join(args.output_dir, "final_model")
    trainer.save_model(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"Training finished. Model saved to: {final_model_path}")


def main() -> None:
    args = parse_args()
    train_qwen_vl(args)


if __name__ == "__main__":
    main()