# qwen_sft Specification

本文档描述当前仓库中通过 `run_sft.sh` 启动的 `qwen_sft` 训练链路在做什么，覆盖入口、数据集清洗、数据加载、训练、评估、产物输出以及实现边界。文档内容基于当前代码状态，重点对应下面这条真实执行路径：

`run_sft.sh -> main.py -> train_and_evaluate(TrainConfig())`

## 1. 文档范围

本文档覆盖的主链路如下：

- `run_sft.sh`
- `main.py`
- `train_config.py`
- `qwen_dataset.py`
- `metrics/metric.py`

本文档不覆盖以下脚本的执行行为，因为它们不会被 `run_sft.sh` 调用：

- `sft_qwen2_5.py`：较早期的训练脚本/原型代码，不在当前入口链路中。
- `infer_qwen2_5.py`：独立推理与可视化脚本，不在训练链路中。
- `test.py`、`zy.py` 等辅助脚本：不在当前入口链路中。

## 2. 一句话概括

当前 `qwen_sft` 默认是在做一个面向 Qwen2.5-VL 的视觉规划 SFT 流程：

- 从原始 JSONL 中读取带图片和对话的样本。
- 将 assistant 输出标准化为两行格式：`coc:...` 和 `trajectory:...`。
- 清洗掉格式不合法、图片缺失、轨迹点数不匹配的样本。
- 按 scene 级别切出 train/val，避免同场景泄漏。
- 用 Qwen2.5-VL 的 chat template 把图文样本编码成训练输入。
- 只监督 assistant 回答对应的 token，不监督用户 prompt。
- 对 `coc` 和 `trajectory` 两段使用不同 loss 权重做加权交叉熵训练。
- 在训练过程中定期对验证集做生成式评估，计算格式有效率、CoC 命中率、动作分类准确率、waypoint 数量准确率、ADE、FDE。
- 训练结束后保存最终模型、评测结果、清洗统计和运行摘要。

## 3. 执行总流程

```mermaid
flowchart TD
    A[run_sft.sh] --> B[设置 Python / W&B / PYTHONPATH]
    B --> C[执行 main.py]
    C --> D[TrainConfig 默认配置]
    D --> E[prepare_cleaned_datasets]
    E --> F[clean_dataset]
    F --> G[split_records_by_scene]
    G --> H[写 train.cleaned.jsonl / val.cleaned.jsonl / cleaning_stats.json]
    H --> I[加载 AutoProcessor 和 AutoModelForImageTextToText]
    I --> J[构建 train_dataset / eval_dataset]
    J --> K[WeightedPlanningTrainer]
    K --> L[Trainer.train]
    L --> M[定期 on_evaluate 触发生成式评估]
    L --> N[训练结束后的最终生成式评估]
    N --> O[保存 final_model / run_summary.json / evaluation 结果]
```

## 4. 入口脚本 `run_sft.sh`

`run_sft.sh` 本身不负责解析训练参数，也不直接处理数据。它做的事情很少，但很关键：

1. 切换当前目录到脚本所在目录。
2. 固定 Python 解释器为：
   `/home/ma-user/anaconda3/envs/pytorch_2_7_1/bin/python`
3. 设置 W&B 相关环境变量。
4. 把当前目录加入 `PYTHONPATH`。
5. `exec` 执行 `main.py`。

默认环境变量如下：

- `WANDB_MODE=online`
- `WANDB_PROJECT=qwen2.5VL_SFT`
- `WANDB_DIR=/home/ma-user/work/qwen_sft/output_improved/wandb`

注意：

- `run_sft.sh` 没有暴露训练超参；当前训练超参主要来自 `TrainConfig` 默认值。
- 如果想改数据路径、训练轮数、batch size、loss 权重等，当前做法是改 `train_config.py`，或者改 `main.py` 中显式读取的配置逻辑。

## 5. 默认配置 `TrainConfig`

当前主流程默认配置如下。

| 字段 | 默认值 | 作用 |
| --- | --- | --- |
| `model_path` | `/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct` | 预训练视觉语言模型路径 |
| `raw_jsonl_path` | `/home/ma-user/work/data/navsim_coc_42106_updated.jsonl` | 原始训练数据 |
| `output_dir` | `/cache/output/after_clean` | 训练输出目录 |
| `cleaned_data_dir` | `/home/ma-user/work/qwen_sft/output_improved/cleaned_data` | 清洗后数据落盘目录 |
| `train_jsonl_path` | `None` | 如果显式提供且文件存在，跳过自动清洗 |
| `val_jsonl_path` | `None` | 如果显式提供且文件存在，跳过自动清洗 |
| `dataset_name` | `navsim_coc` | 传给数据集类的名字 |
| `per_device_train_batch_size` | `4` | 单卡训练 batch size |
| `per_device_eval_batch_size` | `4` | 单卡验证 batch size |
| `gradient_accumulation_steps` | `4` | 梯度累积步数 |
| `epochs` | `3` | 训练 epoch |
| `learning_rate` | `5e-6` | 学习率 |
| `weight_decay` | `0.01` | 权重衰减 |
| `warmup_ratio` | `0.05` | warmup 比例 |
| `max_grad_norm` | `0.1` | 梯度裁剪 |
| `dataloader_num_workers` | `1` | DataLoader worker 数 |
| `eval_ratio` | `0.05` | 验证集比例 |
| `seed` | `42` | 随机种子 |
| `coc_loss_weight` | `2.0` | `coc` 部分 loss 权重 |
| `trajectory_loss_weight` | `1.0` | `trajectory` 部分 loss 权重 |
| `generation_eval_max_samples` | `128` | 生成式评估最多抽样 128 条 |
| `generation_max_new_tokens` | `256` | 生成式评估的最大新 token 数 |
| `expected_waypoint_count` | `12` | 期望轨迹点数 |
| `logging_steps` | `10` | 训练日志步数 |
| `eval_steps` | `1000` | 验证频率 |
| `save_steps` | `1000` | checkpoint 保存频率 |
| `save_total_limit` | `10` | checkpoint 最多保留数量 |
| `attn_implementation` | `flash_attention_2` | 模型注意力实现 |
| `bf16` | `True` | 是否使用 BF16 |

当前默认配置最重要的含义有三个：

1. 默认数据源是 `navsim_coc_42106_updated.jsonl`，说明当前主链路默认面向的是 CoC + trajectory 规划数据，而不是通用 VQA 数据。
2. 默认期望轨迹点数是 12，所以数据清洗、评估和 prompt 规范化都围绕 12 个 future waypoints 在做。
3. 生成式评估默认只评 128 条样本，不一定覆盖整个验证集。

## 6. 输入数据契约

主流程期望原始样本至少具备以下字段：

```json
{
  "id": "sample_id",
  "image": ["obs://.../xxx.jpg"],
  "conversations": [
    {"from": "human", "value": "<image> ... prompt ..."},
    {"from": "gpt", "value": "coc:...\ntrajectory:x1,y1,x2,y2,..."}
  ]
}
```

关键约束如下：

- `conversations` 至少要有两轮，且前两轮能被解释成 user prompt 和 assistant answer。
- `image` 不能为空；字符串会被自动包装成单元素列表。
- assistant 输出需要能被 `metrics/metric.py` 中的 `parse_planning_output` 解析。
- 解析后的轨迹点数需要等于 `expected_waypoint_count`。

assistant 的目标输出格式被当前代码视为规范格式：

```text
coc:<short description>
trajectory:x1,y1,x2,y2,...
```

其中：

- `coc:` 表示 chain of command / driving rationale 风格的一句规划说明。
- `trajectory:` 表示未来轨迹，按逗号拼接的 `(x, y)` 点序列。

## 7. 数据清洗阶段

### 7.1 清洗入口

`main.py` 在 `train_and_evaluate` 里首先调用 `prepare_cleaned_datasets(config)`。

它有两种路径：

1. 如果 `train_jsonl_path` 和 `val_jsonl_path` 已显式提供且文件存在：
   直接复用，不再重新清洗。
2. 否则：
   从 `raw_jsonl_path` 读取原始数据，执行清洗和切分。

### 7.2 原始数据读取

`read_jsonl(path)` 会把非空行逐行读取为字典列表。

### 7.3 waypoint 数量推断

如果没有显式给 `expected_waypoint_count`，代码会先扫描原始数据，用 `detect_dominant_waypoint_count` 找出出现次数最多的轨迹长度作为期望值。

当前默认配置里已经显式写死为 12，因此大多数情况下不会走“自动推断”这条路。

### 7.4 单条样本清洗规则

`clean_single_record(record, expected_waypoint_count)` 会对每条记录做如下处理：

1. 校验 `conversations` 是否至少包含两条。
2. 解析 assistant 第一轮输出，要求格式必须符合：
   `coc:... trajectory:...`
3. 要求 `coc` 非空。
4. 要求轨迹点数严格等于 `expected_waypoint_count`。
5. 要求至少有一张图片。
6. 规范化图片路径，主要处理重复斜杠，以及 `obs://` 路径中的格式问题。
7. 规范化用户 prompt 中的 waypoint 数量描述，例如把 `8 new waypoints` 替换成当前期望值。
8. 规范化 assistant 输出：
   - `coc` 文本会压缩多余空白并补句号。
   - `trajectory` 会被重新格式化成固定两位小数。

如果任一检查失败，样本被丢弃，并记录丢弃原因，例如：

- `invalid_conversations`
- `invalid_target_format`
- `empty_coc`
- `unexpected_waypoint_count`
- `missing_image`

### 7.5 scene 级切分

清洗通过后，`split_records_by_scene` 会按 scene 切 train/val：

- scene key 来自第一张图片路径的倒数第 3 级目录。
- 如果拿不到 scene，则退化为样本 `id`。
- 按 scene 先 shuffle，再按 `eval_ratio` 切出验证集 scene 集合。
- 所有属于同一 scene 的样本只会进入 train 或 val 其中一边。

这一步的目标是降低同场景泄漏，而不是简单地逐条随机抽样。

### 7.6 清洗产物

清洗结果固定写到 `cleaned_data_dir`：

- `train.cleaned.jsonl`
- `val.cleaned.jsonl`
- `cleaning_stats.json`

`cleaning_stats.json` 里会包含：

- 原始样本数
- 清洗后样本数
- 丢弃样本数
- 主导 waypoint 数量
- 各类丢弃原因计数
- train/val 样本数
- train/val scene 数量

## 8. W&B 初始化与数据统计记录

数据清洗完成后，主流程会做两类 W&B 处理：

1. `configure_wandb_env`：设置运行名、缓存目录、项目名、模式。
2. `init_wandb_run`：手动初始化 W&B run，并把配置与数据统计写入 summary。

这里有一个实现细节：

- `TrainingArguments(report_to=[])` 关闭了 Hugging Face Trainer 自带的 W&B 上报。
- 日志上报改由自定义 callback 手动完成。

这样做的结果是，训练日志、生成式评估结果、数据清洗统计、预测样例表、artifact 文件都由当前代码自行控制。

## 9. 模型与处理器加载

主流程使用以下接口加载模型：

- `AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True, padding_side="right")`
- `AutoModelForImageTextToText.from_pretrained(...)`

模型加载的关键设置：

- `dtype=torch.bfloat16`
- `device_map="auto"`
- `trust_remote_code=True`
- `attn_implementation=config.attn_implementation`

加载后还会做三件事：

1. `model.gradient_checkpointing_enable()`：降低显存占用。
2. `model.enable_input_require_grads()`：允许输入梯度相关能力。
3. `model.config.use_cache = False`：兼容训练时的 gradient checkpointing。

## 10. 数据集构建与样本编码

### 10.1 数据集实例化

`build_dataset(...)` 会返回 `QwenLazySupervisedDataset`，分别用于 train 和 eval。

当前传入参数固定为：

- `annotation_path_list=[train_jsonl_path]` 或 `[val_jsonl_path]`
- `data_root=""`
- `sampling_rate=1.0`
- `git_cfg={"patch_size": 14, "temporal_patch_size": 2, "merge_size": 2}`

### 10.2 `QwenLazySupervisedDataset` 的职责

这个类负责把 JSONL 样本转成 Qwen2.5-VL 训练输入。它做的事情包括：

1. 读取 annotation 文件。
2. 给每条样本补上：
   - `data_path`
   - `dataset_name`
3. 把所有样本打平到 `self.list_data_dict`。
4. 随机打乱样本顺序。
5. 内部再加载一个 processor，并更新图像/视频像素策略。

虽然当前主流程主要是图片任务，但这个数据集类本身同时支持 image 和 video。

### 10.3 多轮对话截断

`QwenLazySupervisedDataset._get_item` 在真正编码前，会先调用 `_smart_truncate_conversations(...)`。

截断规则：

- 如果估算 token 数没有超过 `max_tokens`，直接保留。
- 如果 turn 数没有超过 `max_turns`，直接保留。
- 如果超过限制：
  - 默认保留前 `max_turns` 个 turn。
  - 如果 `random_turn_sampling=True`，则随机采样 turn。
- 截断后会同步修正 `image` / `video` 列表，只保留仍被 `<image>` 或 `<video>` 占位符消费到的媒体。

当前默认值：

- `max_turns=50`
- `max_tokens=6000`
- `random_turn_sampling=False`

### 10.4 从原始样本构造 chat messages

`_build_messages(item, base_path)` 负责把原始格式转换为 processor 能理解的 message 列表。

核心规则：

- `human -> user`
- `gpt -> assistant`
- `system -> system`

对于 user turn：

- 按 `<image>` 和 `<video>` 占位符切分文本。
- 依次从图片池/视频池中消费媒体。
- 文本段被包装为 `{"type": "text", "text": ...}`。

对于 assistant turn：

- 只保留纯文本 content。

严格约束：

- 如果 `<image>` 占位符数量多于提供的图片数，会直接报错。
- 如果编码结束后还有未消费的图片或视频，也会直接报错。

这意味着当前数据格式必须满足一个强约束：

`所有 user turn 中的 <image> / <video> 数量，必须和样本内实际媒体数量严格匹配。`

### 10.5 图文编码与 label 构造

`preprocess_qwen_visual(...)` 会调用：

```python
processor.apply_chat_template(
    messages,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    video_fps=2,
    video_max_frames=video_max_frames,
)
```

然后构造训练标签：

- `labels` 初始全部填成 `IGNORE_INDEX=-100`
- 只把 assistant 回答对应的 token 区间复制到 `labels`
- 用户 prompt、system prompt、以及不该监督的位置全部保持 `-100`

这意味着当前训练是典型的“只监督 assistant answer”的 SFT。

这里还有一个值得注意的实现细节：

- 代码通过查找 chat template 里的特定 token id 来识别 assistant 片段。
- 当前逻辑显式依赖模板中的 token 边界值 `77091` 和 `151645`。

这带来一个隐含约束：

`如果未来更换模型、tokenizer 或 chat template，这段 label 构造逻辑有可能失效，需要重新验证。`

### 10.6 Data Collator

`DataCollatorForSupervisedDataset` 负责把单条样本拼成 batch：

- `input_ids` 用 `pad_token_id` 右侧补齐。
- `labels` 用 `IGNORE_INDEX` 补齐。
- `position_ids` 按最长序列长度补齐并拼接。
- 图像张量 `pixel_values`、视频张量 `pixel_values_videos` 和对应网格信息会被拼接。

最终 batch 至少包含：

- `input_ids`
- `labels`
- `attention_mask`
- `position_ids`
- `pixel_values`
- `image_grid_thw`
- `pixel_values_videos`
- `video_grid_thw`

## 11. 训练目标与自定义 loss

### 11.1 为什么不是普通 Trainer loss

主流程没有直接使用模型默认 loss，而是定义了 `WeightedPlanningTrainer(Trainer)`。

目的：

- 对 `coc` 和 `trajectory` 两部分使用不同权重。
- 强化 `coc` 文本对训练目标的贡献。

### 11.2 分段逻辑

`WeightedPlanningTrainer` 在初始化时会把字符串 `trajectory:` 编码成 token 序列，并在每一条 label 上查找这个子序列的位置。

权重规则：

- `trajectory:` 之前的有效 label token 使用 `coc_loss_weight`
- `trajectory:` 及之后的有效 label token 使用 `trajectory_loss_weight`
- 如果找不到 `trajectory:` 段，就退回普通权重 `1.0`

默认权重为：

- `coc_loss_weight = 2.0`
- `trajectory_loss_weight = 1.0`

### 11.3 最终 loss 形式

训练 loss 是 shift 后 token 级交叉熵的加权平均：

1. 对 `logits[..., :-1, :]` 与 `labels[..., 1:]` 做对齐。
2. 计算逐 token 的 `CrossEntropyLoss(reduction="none")`。
3. 乘上上述位置权重。
4. 对有效 token 做归一化平均。

因此，当前训练目标不是简单“逐 token 平均交叉熵”，而是“CoC 更重、trajectory 次之”的加权目标。

## 12. Trainer 参数与训练行为

`train_and_evaluate` 在构建 `TrainingArguments` 时，关键行为如下：

- `logging_strategy="steps"`
- `eval_strategy="steps"`
- `save_strategy="steps"`
- `eval_steps=config.eval_steps`
- `save_steps=config.save_steps`
- `load_best_model_at_end=True`
- `metric_for_best_model="eval_loss"`
- `greater_is_better=False`
- `lr_scheduler_type="cosine"`
- `optim="adamw_torch"`
- `remove_unused_columns=False`
- `bf16=config.bf16`
- `report_to=[]`

warmup 步数不是直接写死，而是通过数据集规模动态计算：

1. `total_train_batches = ceil(len(train_dataset) / per_device_train_batch_size)`
2. `updates_per_epoch = ceil(total_train_batches / gradient_accumulation_steps)`
3. `total_train_steps = max(1, updates_per_epoch * epochs)`
4. `warmup_steps = max(1, int(total_train_steps * warmup_ratio))`

另外有一个显式约束：

```text
save_steps 必须是 eval_steps 的整数倍
```

否则代码会在训练开始前直接抛错。这么做是为了保证“best model 与保存策略”的加载逻辑稳定。

## 13. 训练过程中的两类评估

当前主流程实际上有两套评估：

### 13.1 Trainer 自带的 `eval_loss`

Trainer 在 `eval_dataset` 上做常规前向，得到 `eval_loss`。这个值用于：

- 日志展示
- 选择 best model

### 13.2 自定义生成式评估

除了 `eval_loss` 以外，代码还会在每次 `on_evaluate` 回调时执行真正的生成式评估：

- 用模型对验证集样本直接 `generate`
- 把文本输出和 reference 做解析与比较
- 计算结构化指标

这部分由 `GenerationEvalCallback` 完成。

## 14. 生成式评估详细流程

### 14.1 评估样本选择

`run_generation_evaluation(...)` 会先读取整个验证集 JSONL，然后按以下规则选样：

- 如果验证集大小不超过 `generation_eval_max_samples`，全量评估。
- 如果超过，则按 `seed` 随机抽样最多 `generation_eval_max_samples` 条。

默认上限是 128 条。

### 14.2 构造生成输入

`build_generation_inputs(record)` 会：

1. 读取样本中的图片路径。
2. 通过 `load_image` 把图片加载成 PIL Image。
3. 读取 user prompt。
4. 按 `<image>` 占位符切分 prompt。
5. 把图片和文本片段重新组装成一条 user message。

`load_image` 支持以下来源：

- `http://` / `https://`
- `obs://`
- 本地文件路径
- base64 编码字符串

因此，当前训练与评估都兼容 OBS 图片路径。

### 14.3 生成策略

`generate_prediction(...)` 的生成配置是：

- `do_sample=False`
- `max_new_tokens=config.generation_max_new_tokens`
- `pad_token_id=processor.tokenizer.eos_token_id`

这说明当前主流程在评估时采用贪心/确定性生成，而不是采样生成。

### 14.4 评估指标

生成结果会调用 `metrics/metric.py` 中的 `evaluate_prediction_pairs(...)`。

该模块的评估逻辑基于 `parse_planning_output` 解析输出，再计算如下指标：

- `sample_count`
- `valid_format_rate`
  - 预测文本能否成功解析成 `coc + trajectory`
- `coc_exact_match_rate`
  - 归一化后 `coc` 文本是否与 reference 完全一致
- `action_accuracy`
  - 把 CoC 文本归类为 `stop / yield / keep_distance / keep_lane / accelerate / slow_down / other` 后，类别是否一致
- `waypoint_count_accuracy`
  - 预测轨迹点数是否等于目标数量
- `trajectory_ade`
  - Average Displacement Error，逐点欧氏距离平均值
- `trajectory_fde`
  - Final Displacement Error，最后一个对齐点的欧氏距离

这里的 ADE/FDE 计算方式是：

- 只要预测和参考各自都至少有一个点，就可计算。
- 对齐长度按 `min(len(pred), len(ref))` 处理。
- `expected_waypoint_count` 默认来自 `TrainConfig.expected_waypoint_count`。

最后 `format_metrics(...)` 会把浮点数四舍五入到 6 位小数。

### 14.5 训练中间评估产物

每次 `on_evaluate` 触发后，结果会写到：

- `output_dir/evaluation/step_<global_step>/generation_eval_predictions.jsonl`
- `output_dir/evaluation/step_<global_step>/generation_eval_metrics.json`

如果 W&B 已启用，还会额外记录：

- `generation_eval/*` 指标
- 预测样例表
- artifact 文件

## 15. 训练结束后的最终评估与保存

`trainer.train()` 返回后，主流程还会再执行一次完整的生成式评估。

最终评估产物写在：

- `output_dir/evaluation/generation_eval_predictions.jsonl`
- `output_dir/evaluation/generation_eval_metrics.json`

随后主流程执行：

1. `trainer.save_model(final_model_path)`
2. `processor.save_pretrained(final_model_path)`
3. 写出 `run_summary.json`

其中：

- `final_model_path = output_dir/final_model`
- `run_summary.json` 会记录：
  - `train_jsonl_path`
  - `val_jsonl_path`
  - `final_model_path`
  - `generation_metrics`
  - `config`

如果 W&B 处于可用状态，还会在训练结束时：

- 将最终生成式指标写入 summary
- 上传最终预测表
- 上传包含 `run_summary.json`、评测文件、清洗统计的 artifact
- 调用 `wandb_run.finish()` 结束 run

## 16. 最终输出目录结构

按默认配置，主要输出会出现在以下位置：

### 16.1 清洗数据目录

`/home/ma-user/work/qwen_sft/output_improved/cleaned_data`

包含：

- `train.cleaned.jsonl`
- `val.cleaned.jsonl`
- `cleaning_stats.json`

### 16.2 训练输出目录

`/cache/output/after_clean`

典型包含：

- `checkpoint-*`
- `evaluation/`
- `final_model/`
- `run_summary.json`
- `wandb/`

### 16.3 评估目录

`/cache/output/after_clean/evaluation`

典型包含：

- `step_1000/`, `step_2000/` 等中间评估目录
- `generation_eval_predictions.jsonl`
- `generation_eval_metrics.json`

## 17. 当前实现的边界与注意事项

### 17.1 默认是 12 个 waypoint

当前 `TrainConfig.expected_waypoint_count=12`，因此：

- 数据清洗会丢弃非 12 点轨迹样本。
- prompt 中的 waypoint 数量也会被规范化成 12。
- 评估时的 `waypoint_count_accuracy` 默认也按 12 点检查。

如果未来要切到 8 点或其他点数，需要同时检查：

- 原始数据
- 清洗逻辑
- prompt 文本
- 评估指标口径

### 17.2 评估不是全量验证集

默认 `generation_eval_max_samples=128`，因此生成式评估可能只是验证集子集，不代表完整 val 全量结果。

### 17.3 label 构造依赖 chat template token 边界

`preprocess_qwen_visual` 依赖当前模板中的特定 token id 去识别 assistant 段落。这是一个实现上较脆弱的点，升级模型或 tokenizer 时必须复验。

### 17.4 数据集类支持视频，但主流程默认主要走图片路径

虽然 `qwen_dataset.py` 支持 `<video>`、视频加载和视频张量拼接，但 `main.py` 当前默认场景主要是带 `image` 的规划样本。

### 17.5 `run_sft.sh` 只负责启动，不负责参数编排

也就是说：

- 训练参数的单一事实来源仍然是 `TrainConfig`。
- `run_sft.sh` 更多只是一个固定环境启动器。

## 18. 非主链路脚本说明

为了避免误解，补充说明几个相邻脚本的定位：

- `sft_qwen2_5.py`
  - 这是另一个训练脚本，里面也有训练逻辑，但当前 `run_sft.sh` 不会进入这里。
  - 它不能代表当前主链路的真实行为。

- `infer_qwen2_5.py`
  - 这是独立推理脚本，支持加载模型、构建 prompt、逐条生成、解析规划结果、做可视化。
  - 它不是训练中的评估实现；训练评估真正走的是 `main.py` 中的 `run_generation_evaluation`。

## 19. 总结

当前 `qwen_sft` 的 `run_sft` 主流程本质上是一条“先清洗标准化规划数据，再做视觉规划 SFT，并在训练中持续做结构化生成式评估”的完整链路。

它的设计重点不是通用聊天，而是以下几个方面：

- 对规划输出格式的强约束
- 对 train/val scene 泄漏的规避
- 对 CoC 与 trajectory 两段差异化加权训练
- 对生成结果做结构化、可比较的指标评估

如果后续要改这个流程，最值得优先关注的点通常是：

1. `TrainConfig` 中的数据路径和 waypoint 数量。
2. `clean_single_record` 的格式清洗规则。
3. `preprocess_qwen_visual` 的 label mask 逻辑。
4. `WeightedPlanningTrainer` 的 loss 权重设计。
5. `run_generation_evaluation` 的样本数和指标口径。