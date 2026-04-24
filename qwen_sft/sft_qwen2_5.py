import os
import json
import torch
import base64
import warnings
import requests
import numpy as np
from io import BytesIO
from datetime import datetime
from typing import Dict, List, Optional, Callable, Union
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    # DataCollatorForSeq2Seq,
    # requires_backends
)
from qwen_dataset import QwenLazySupervisedDataset, DataCollatorForSupervisedDataset, make_supervised_data_module

# OBS相关依赖
import moxing as mox
# 视频加载相关依赖（按需安装）
try:
    import cv2
    is_cv2_available = True
except ImportError:
    is_cv2_available = False

try:
    import decord
    is_decord_available = True
except ImportError:
    is_decord_available = False

try:
    import av
    is_av_available = True
except ImportError:
    is_av_available = False

try:
    import torchvision
    is_torchvision_available = True
except ImportError:
    is_torchvision_available = False

try:
    import yt_dlp
    is_yt_dlp_available = True
except ImportError:
    is_yt_dlp_available = False

warnings.filterwarnings("ignore")


def configure_offline_wandb(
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
    wandb_cache_dir = os.path.join(wandb_dir, ".cache")
    os.makedirs(wandb_cache_dir, exist_ok=True)

    os.environ.setdefault("WANDB_MODE", os.environ.get("WANDB_MODE", "online"))
    os.environ.setdefault("WANDB_PROJECT", "qwen2.5VL_SFT")
    os.environ.setdefault("WANDB_NAME", run_name)
    os.environ.setdefault("WANDB_DIR", wandb_dir)
    os.environ.setdefault("WANDB_CACHE_DIR", wandb_cache_dir)

    print(
        f"=== W&B模式: mode={os.environ['WANDB_MODE']}, project={os.environ['WANDB_PROJECT']}, "
        f"run={os.environ['WANDB_NAME']}, dir={os.environ['WANDB_DIR']} ==="
    )
    return os.environ["WANDB_NAME"]


# ===================== 6. 训练主函数 =====================
def train_qwen_vl(
    model_path: str,
    train_jsonl_path: str,
    output_dir: str,
    batch_size: int = 2,
    epochs: int = 3,
    lr: float = 5e-5,
):
    """
    训练主函数（支持OBS数据+多图片）
    Args:
        model_path: 模型本地路径
        train_jsonl_path: 训练集JSONL路径（本地/OBS路径均可）
        output_dir: 模型保存路径
        batch_size: 批次大小
        epochs: 训练轮数
        lr: 学习率
    """
    run_name = configure_offline_wandb(
        output_dir=output_dir,
        train_jsonl_path=train_jsonl_path,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
    )

    # 1. 加载模型和处理器
    print("=== 加载模型和处理器 ===")
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="right"
    )
    
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2"  # 可选：启用Flash Attention
    )
    
    # 显存优化
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # # 2. 加载数据集
    train_dataset = QwenLazySupervisedDataset(
        dataset_name='nuscenes_recogdrive',
        processor_path=model_path,
        annotation_path_list=[train_jsonl_path],
        data_root='',
        sampling_rate=1.0,
        git_cfg=dict(patch_size=14,
                        temporal_patch_size=2,
                        merge_size=2)
    )

    # # 3. 数据整理器
    data_collator = DataCollatorForSupervisedDataset(
        processor.tokenizer
    )
    # 4. 训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        run_name=run_name,
        logging_dir=os.path.join(output_dir, "logs"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        num_train_epochs=epochs,
        max_grad_norm=0.1,
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=10,
        save_total_limit=1, #系统盘只有90G，所以存一个模型最多
        fp16=False,  # 混合精度训练
        bf16=True,
        remove_unused_columns=False,
        dataloader_num_workers=1,
        dataloader_pin_memory=True,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        report_to="wandb",
        seed=42
    )

    # 5. 创建Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator
    )

    # 6. 开始训练
    print("=== 开始训练 ===")
    trainer.train()

    # 7. 保存模型
    final_model_path = os.path.join(output_dir, "final_model")
    trainer.save_model(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"训练完成！模型保存至: {final_model_path}")

# ===================== 7. 快速启动入口 =====================
if __name__ == "__main__":
    # 配置参数（替换为你的实际路径）
    MODEL_PATH = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
    TRAIN_JSONL_PATH = "/home/ma-user/work/qwen_VQA/output/dataset_navsim_recogdrive_updated.singleturn_sft.jsonl"  # OBS标注路径
    OUTPUT_DIR = "/cache/output/vqa_qwen"
    batch_size = 10

    # # 启动训练前先验证OBS连接
    # test_obs_path = "obs://yw-2030-extern/Partner_Zhu/nuscenes/1.0/samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542801295412460.jpg"
    # try:
    #     test_img = load_image(test_obs_path)
    #     print(f"✅ OBS图片加载测试成功，图片尺寸: {test_img.size}")
    # except Exception as e:
    #     print(f"❌ OBS图片加载测试失败: {e}")

    # 启动训练（直接使用集成OBS的接口）
    train_qwen_vl(
        model_path=MODEL_PATH,
        train_jsonl_path=TRAIN_JSONL_PATH,
        output_dir=OUTPUT_DIR,
        batch_size=batch_size,  # 根据显存调整
        epochs=1,
        lr=5e-6
    )
