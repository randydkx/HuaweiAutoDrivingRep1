import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional


@dataclass
class TrainConfig:
	model_path: str = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
	raw_jsonl_path: str = "/home/ma-user/work/data/navsim_coc_42106_updated.jsonl"
	output_dir: str = "/cache/output/after_clean"
	cleaned_data_dir: str = "/home/ma-user/work/qwen_sft/output_improved/cleaned_data"
	train_jsonl_path: Optional[str] = None
	val_jsonl_path: Optional[str] = None
	dataset_name: str = "navsim_coc"
	per_device_train_batch_size: int = 4
	per_device_eval_batch_size: int = 4
	gradient_accumulation_steps: int = 4
	epochs: int = 3
	learning_rate: float = 5e-6
	weight_decay: float = 0.01
	warmup_ratio: float = 0.05
	max_grad_norm: float = 0.1
	dataloader_num_workers: int = 1
	eval_ratio: float = 0.05
	seed: int = 42
	coc_loss_weight: float = 2.0
	trajectory_loss_weight: float = 1.0
	generation_eval_max_samples: int = 500
	generation_max_new_tokens: int = 256
	expected_waypoint_count: int = 8
	save_total_limit: int = 10 # 一共保存多少个checkpoint
	logging_steps: int = 10
	eval_steps: int = 1000
	save_steps: int = 1000
	wandb_project: str = "qwen2.5VL_SFT"
	wandb_mode: str = field(default_factory=lambda: os.environ.get("WANDB_MODE", "online"))
	wandb_name: Optional[str] = None
	wandb_prediction_table_rows: int = 20
	attn_implementation: str = "flash_attention_2"
	bf16: bool = True

	def to_dict(self) -> Dict[str, object]:
		return asdict(self)
