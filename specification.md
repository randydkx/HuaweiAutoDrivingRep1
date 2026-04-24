

任务目标：
SFT-VQA：基于 RecogDrive 数据完成 VQA 微调实验，并形成可复现的数据处理、训练和评测流程。由于 NAVSIM-ReCogDrive 本身不是轨迹标签数据，ADE 评测默认使用 NAVSIM-Traj 验证集完成。
SFT-CoC：基于 CoC 数据完成规划/轨迹微调实验，统一未来 4s 为 8 个轨迹点，并在独立验证集上评测模型性能，输出 ADE 为主的轨迹指标。

## 1. 默认执行口径

- 本任务涉及两类 RecogDrive 子集：NAVSIM-ReCogDrive（VQA）和 NAVSIM-Traj（轨迹预测）。
- SFT-VQA 的训练数据默认以 NAVSIM-ReCogDrive 单轮化后的 VQA 数据为主，并按 `mixing_ratio=VQA:Traj` 混入一部分剔除验证样本后的 NAVSIM-Traj 训练候选数据。
- SFT-VQA 的轨迹评测默认使用 NAVSIM-Traj 验证集做迁移评测，指标为 ADE；如果后续需要评估 VQA 本身，可额外补充人工抽检或文本指标，但不替代 ADE 主指标。
- SFT-CoC 的训练数据默认使用清洗后的 CoC 8 点轨迹数据，验证集来自同一数据源的固定划分。
- SFT-VQA 支持新增第三组“混合训练”实验；混合比例通过 `mixing_ratio` 控制，且 NAVSIM-Traj 的 `::500` 验证样本不得参与训练。
- `qwen2_5_vl` 的训练、在线 generation eval、离线导出必须统一显式使用当前配置的默认 system：`You are an autonomous driving planning model.`，不允许再出现“训练依赖模板自动补 system、生成侧缺失 system”的分叉路径。
- 所有新生成的 trajectory 标签统一使用结构化格式：`trajectory:[(+x.xx,+y.yy),...]`。旧的裸 CSV `trajectory:x1,y1,...` 仅允许作为历史产物的兼容解析输入，不再允许作为新的 train/eval 标准格式。

## 2. 当前代码现状与需要补齐的差异

- 当前训练入口建议沿用 `qwen_VQA/vqa.py` 和 `qwen_VQA/run_sft.sh`，避免重复维护新入口。
- `qwen_VQA/vqa.py` 当前默认按 `eval_ratio` 做随机切分，不满足本任务要求的固定验证集划分方式；需要支持显式传入 train/eval 文件，或支持固定步长切分模式。
- `qwen_sft/metrics/metric.py` 已提供 `trajectory_ade`、`trajectory_fde`、`valid_format_rate`、`waypoint_count_accuracy` 等计算逻辑，可直接复用到评测脚本。
- `qwen_sft/train_config.py` 和 `qwen_sft/infer_qwen2_5.py` 当前默认 waypoint 数为 12，而本任务要求统一为 8 个未来点；训练、推理、评测三端必须统一口径。
- 当前 `data/navsim_coc_42106_updated.jsonl` 中已经存在“prompt 写 8 new waypoints，但 label 中 trajectory 仍为 12 点”的样本，说明该文件不能直接作为最终训练集，需要重新清洗。
- NAVSIM-Traj 是轨迹数据，可能不天然满足 `coc:` + `trajectory:` 两行格式；如果评测脚本复用现有 planning metric，需要增加 trajectory-only 兼容逻辑，或者在预处理阶段统一包装为评测可解析的格式。
- 历史版本存在真实的 train/infer mismatch：ms-swift 的 `qwen2_5_vl` 模板在缺失 system 时会补默认 system，而旧 generation eval 路径不会；当前实现必须通过统一的 `build_messages` 路径显式补齐该 system。
- 历史版本的 trajectory label 使用裸 float CSV，容易在自由生成时塌缩成 `trajectory:1.`、`trajectory:2.` 这类“只学到第一个 waypoint 前缀”的失败模式；当前规范已改为带括号和固定符号位的结构化轨迹格式以降低该风险。

## 3. 数据来源

### 3.1 RecogDrive 数据下载

- 链接：https://github.com/xiaomi-research/recogdrive?tab=readme-ov-file#driving-pretraining-datasets
- 需要的数据子集：
	- NAVSIM-Traj：轨迹数据，prompt 包含历史轨迹，response 包含未来 4s 轨迹，共 8 个点。
	- NAVSIM-ReCogDrive：VQA 数据，原始格式为多轮对话。

### 3.2 CoC 数据下载

- 原始路径：`obs://yw-2030-extern/Partner_Zhu/navsim_coc/navsim_coc_42106.jsonl`

## 4. 目标产物

- 一套可复现的数据预处理流程，能够从原始数据生成最终训练集和验证集。
- 一套固定且可复现的 train/val 划分结果，至少保存验证集文件和对应的 split 清单。
- 两组微调实验结果：SFT-VQA、SFT-CoC。
- 一套统一评测产物，至少包括：`metrics.json`、`generations.jsonl`、运行配置、模型输出目录。
- 一份结果汇总表，记录数据版本、训练配置、`mixing_ratio`、验证集来源、ADE/FDE/格式指标。

推荐的数据产物命名如下，可根据现有目录风格调整，但需保持语义清晰：

- `data/navsim_recogdrive_vqa.singleturn.jsonl`
- `data/navsim_traj_85k.jsonl`
- `data/navsim_traj_85k.manifest.json`
- `data/navsim_traj_85k.train.jsonl`
- `data/navsim_traj_85k.eval.jsonl`
- `data/navsim_traj_85k.split_manifest.json`
- `data/navsim_coc_42106_8pt.train.jsonl`
- `data/navsim_coc_42106_8pt.eval.jsonl`
- `output/<exp_name>/split_manifest.json`
- `output/<exp_name>/evaluation/*_metrics.json`
- `output/<exp_name>/evaluation/*_generations.jsonl`

## 5. 数据处理要求

### 5.1 通用要求

- 所有图片路径统一修正为前缀：`obs://yw-2030-extern/Partner_Zhu/navsim/navsim-data/sensor_blobs/trainval`
- 统一检查每条样本的 JSONL 结构，至少保证字段包含：`id`、`image`、`conversations`。
- 所有用于训练和评测的图片路径都必须可被现有数据加载逻辑读取。
- 预处理阶段必须输出统计信息，至少包括：原始样本数、保留样本数、丢弃样本数、丢弃原因分布、轨迹点数分布。
- 训练集与验证集必须无重叠；无论采用何种切分方式，都需要把最终 split 固化为文件，不允许每次训练时重新随机切分。

### 5.2 NAVSIM-ReCogDrive（VQA）处理要求

- 原始多轮对话需要改造成单轮对话，以降低单条样本长度并提高训练效率。
- 转换后的每条样本只保留 1 组问答，即 `conversations` 中只保留 1 个 `human` turn 和 1 个 `gpt` turn。
- 同一原始样本拆成多条单轮样本时，需要复用同一张图片及其元信息，并生成新的唯一 `id`，例如基于原始 `id` 加 turn 索引。
- 如果某一轮问题存在对前文强依赖，无法单独成立，则该轮需要丢弃或重写，不应直接保留成错误单轮样本。
- 输出文件需作为 SFT-VQA 的主训练数据。

### 5.3 NAVSIM-Traj（轨迹）处理要求

- 该数据集用于统一的轨迹验证，并支持按 `mixing_ratio=VQA:Traj` 混入 SFT-VQA 训练，但混入部分必须严格排除验证子集。
- 需要先从 `data/navsim_1view_4s_onlytraj_668k.json` 中按“规范化后的前视图图片路径”提取出与 `data/dataset_navsim_recogdrive_updated.jsonl` 唯一图片集合完全对齐的子集，并保存为 `data/navsim_traj_85k.jsonl`。
- `navsim_traj_85k.jsonl` 的顺序应与 `dataset_navsim_recogdrive_updated.jsonl` 中“每张唯一前视图第一次出现的顺序”一致，作为后续 VQA 对齐验证集和剩余轨迹训练候选集的基准数据源。
- 当前已验证：`dataset_navsim_recogdrive_updated.jsonl` 对应的唯一前视图数为 85109，且这 85109 张图像在 `navsim_1view_4s_onlytraj_668k.json` 中全部存在匹配，无未对齐样本。
- 需要确认每条样本的未来轨迹确实是 4s / 8 点；如果原始数据中存在异常点数，需要在预处理阶段修正或丢弃。
- NAVSIM-Traj 的标准 assistant 输出格式必须统一为 `trajectory:[(+x.xx,+y.yy),...]`，共 8 个 `(x, y)` pair；坐标必须保留符号和两位小数，但整数位前不再做零填充，例如 `(+7.35,-0.15)`、`(+0.00,+12.40)`；新的 train/eval 数据不再允许写成裸 CSV。
- NAVSIM-Traj 的 human prompt 需要显式追加输出约束，要求模型只输出一行 `trajectory:[...]`，并且使用如下模板约束：`Each pair must use signed decimals with exactly 2 decimal places, with no zero-padding before the integer part (for example: (+7.35,-0.15), (+0.00, +12.40)).`
- 当前代码已经修复这一点：当显式传入 `TRAJECTORY_EVAL_JSONL_PATH` 时，会先规范化到 `swift_data/navsim_traj_85k.eval.trajectory_eval.eval.jsonl`，再生成对应的 swift eval 文件。
- 当前代码已通过显式 system 对齐和结构化 `trajectory:[(+x.xx,+y.yy),...]` 目标格式降低该风险，但坐标整数位不再做零填充；仍需通过后续 checkpoint 验证 free-running generation 是否真正恢复完整 8 点输出。
- 新的训练标签、显式 trajectory eval reference、warmup traj-only 数据和 mixed traj component 数据都必须统一为 `trajectory:[(+x.xx,+y.yy),...]`，并遵循“保留符号和两位小数、整数位不补零”的坐标格式。
- 默认验证集划分方式采用固定步长采样：`val_list = data_list[::500]`。
- 按给定说明，原始数据共 85109 条时，默认可得到约 170 条验证样本；实际数量以预处理脚本输出为准。
- 当前对齐子集已经进一步固化为 `data/navsim_traj_85k.train.jsonl` 与 `data/navsim_traj_85k.eval.jsonl` 两个文件，其中 `eval` 严格对应 `navsim_traj_85k.jsonl[::500]`，`train` 为其余样本；对应统计写入 `data/navsim_traj_85k.split_manifest.json`。
- 除验证集外的其余样本可保留为训练候选集，供后续扩展实验使用。
- 若参与 SFT-VQA 混合训练，只允许从去除 `::500` 验证样本后的剩余轨迹 train 候选集中取样，禁止任何验证样本回流训练。
- 若后续改用其他划分方式，必须满足两个条件：
	- 验证集不进入训练集。
	- 划分逻辑、随机种子、样本 id 清单需要固化到文档或 split manifest 中。

### 5.4 CoC 数据处理要求

- 修正图片路径前缀，规则与通用要求一致。
- 当前 label 中存在 12 个轨迹点，需要截取前 8 个点作为未来 4s 轨迹，删除第 9 到第 12 个点。
- 除截断 label 外，还必须检查 prompt 中的 waypoint 描述与 label 保持一致。如果 prompt 写的是 `8 new waypoints`，则 label 也必须严格对应 8 个点。
- 建议统一 CoC 样本输出格式为：

	`coc:<one short sentence>`

	`trajectory:[(+x1.xx,+y1.yy),(+x2.xx,+y2.yy),..., (+x8.xx,+y8.yy)]`

- 所有轨迹类样本都应在清洗后保证 `trajectory:[...]` 中恰好包含 8 个 `(x, y)` 点，不允许再出现 12 点样本混入训练或评测。
- CoC 的 human prompt 也需要显式要求模型只输出两行：第一行 `coc:`，第二行 `trajectory:[...]`；禁止额外解释文本混入答案。
- 验证集划分默认参考 NAVSIM-Traj 的固定步长方式，也可采用其他固定划分，但需要保存最终 split 文件。

## 6. 代码与脚本层面的工作项

### 6.1 数据预处理脚本

- 新增或整理 1 个统一的数据预处理入口，负责完成：
	- 图片路径修正
	- NAVSIM-ReCogDrive 多轮转单轮
	- NAVSIM-Traj 固定验证集划分
	- CoC 12 点裁剪到 8 点
	- 数据质量统计和 split manifest 输出
- 预处理脚本需要支持重复运行，不依赖手工修改中间文件。

### 6.2 训练入口改造

- `qwen_VQA/vqa.py` 需要补充显式 train/eval 文件支持，避免训练时再按 `eval_ratio` 随机拆分。
- 如果短期内不改训练脚本，则至少需要新增一个包装脚本，先生成固定 train/eval 文件，再将其明确传给训练流程。
- SFT-VQA 和 SFT-CoC 需要使用不同的 `TRAIN_JSONL_PATH`、`OUTPUT_DIR`、`DATASET_NAME`，不能共用同一输出目录。
- 训练入口需要支持 `mixing_ratio` / `MIXING_RATIO` 和对应的 NAVSIM-Traj source path，用于构建 VQA+Traj 混合训练集，并在 manifest 中记录真实混入样本数。
- 所有实验的 seed、batch size、epoch、learning rate、是否启用 FSDP/DeepSpeed 等配置都需要固化记录。

### 6.3 推理与 ADE 评测脚本

- 需要新增统一评测脚本，对验证集运行生成式推理，并将结果保存为 JSONL。
- 评测脚本优先复用 `qwen_sft/metrics/metric.py` 中已有的解析和指标函数。
- 对于 NAVSIM-Traj，如果其标签不是 `coc:` + `trajectory:` 格式，需要新增 trajectory-only 解析逻辑，或者在预处理阶段做兼容包装。
- trajectory generation eval 必须通过与训练相同的消息构造路径补齐默认 system，并在 trajectory-only 任务上从 `trajectory:[(` 开始续写，以锚定第一个 waypoint 的左括号，避免再次引入 train/infer mismatch。
- trajectory generation eval / 离线导出在 Qwen2.5-VL checkpoint 上必须显式只使用真正的 chat EOS（`<|im_end|>`）作为停止符，并禁止把 `<|endoftext|>` / pad token 当作可生成内容；否则 full-tune checkpoint 容易在 `trajectory:[(2.`、`trajectory:[(3.` 这类片段上被 pad 误触发早停。
- 解析层必须兼容历史裸 CSV 产物，便于回放旧实验；但新的 reference / generated target 格式统一以 `trajectory:[(+x.xx,+y.yy),...]` 为准。
- CoC / planning 的 `valid_format_rate` 必须按规范化的两行输出做严格判定：只有 `coc:<sentence>` + 下一行 `trajectory:[(+x.xx,+y.yy),...]` 才算格式有效；若只是能从宽松浮点串里提取出轨迹点，则只可用于辅助 ADE/FDE 分析，不能计入格式正确率。
- 评测结果至少输出以下指标：
	- `trajectory_ade`
	- `trajectory_fde`
	- `valid_format_rate`
	- `waypoint_count_accuracy`
- 其中 ADE 为主指标，FDE 和格式指标为辅助指标，防止模型通过输出错误点数获得失真的低误差结果。

### 6.4 运行脚本与实验模板

- `qwen_VQA/run_sft.sh` 需要补充至少两组可直接运行的实验模板：
	- SFT-VQA
	- SFT-VQA-Mix
	- SFT-CoC
- 如果使用 `run_swift.sh` 作为备选方案，也需要同步补齐 8 点轨迹和固定验证集的配置说明；其中仅 VQA 默认开启 `mixing_ratio=1:1`，`traj` / `coc` 任务默认必须关闭 mixing。
- 额外提供 `run_swift_lora.sh` 作为 trajectory-only LoRA 启动脚本：默认使用 `navsim_traj_85k.train.jsonl` / `navsim_traj_85k.eval.jsonl` 显式 split，关闭混合训练与额外 transfer target，并使用更密集的小样本诊断配置（默认 `EVAL_STEPS=10`、`STEP_GENERATION_MAX_SAMPLES=8`、`TRAIN_GENERATION_EVAL_MAX_SAMPLES=4`、`MAX_EVALUATION_EXAMPLES=64`）以便尽早判断 free-running trajectory 是否学会。
- `run_swift_lora.sh` 默认会清理父 shell 中残留的 batch size / eval cadence / device 等训练环境变量，避免从旧的 `run_swift.sh` 会话继承错误参数；只有显式设置 `RESPECT_EXISTING_SWIFT_ENV=true` 时才保留这些旧导出值。
- `run_swift_traj_only.sh` 作为 trajectory-only full-tune 启动脚本时，默认学习率应保持在 `5e-6` 量级，并把 `MAX_LENGTH` 提升到 `6000`，避免把 Qwen2.5-VL 的视觉 token 预算压得过紧后进一步放大 free-running 格式塌缩。
- 所有实验需要区分 base model、数据版本、输出目录和评测目录，避免文件互相覆盖。

## 7. 训练与评测执行方案

### 7.1 SFT-VQA 实验

- 训练数据：NAVSIM-ReCogDrive 单轮化后的 VQA 数据，可按 `mixing_ratio=VQA:Traj` 混入一部分去除 `::500` 验证子集后的 NAVSIM-Traj 训练候选样本。
- 当前 `run_swift.sh` 的 VQA 默认配置已切换为：主训练源使用 `dataset_navsim_recogdrive_updated.singleturn_sft.jsonl`，轨迹混合训练源使用 `navsim_traj_85k.train.jsonl`，轨迹评测源使用 `navsim_traj_85k.eval.jsonl`。
- 训练目标：提升视觉问答理解和驾驶场景语言对齐能力。
- 验证方式：
	- 主验证：在 NAVSIM-Traj 固定验证集上进行轨迹迁移评测并计算 ADE。
	- 可选补充：抽样查看 VQA 生成质量，用于定性分析。
- 输出要求：保存训练配置、checkpoint、最终评测指标和若干生成样例。

### 7.2 SFT-CoC 实验

- 训练数据：清洗后的 CoC 8 点轨迹 train 集。
- 训练目标：提升 CoC 与轨迹联合生成能力，确保输出格式稳定且轨迹误差可控。
- 验证方式：
	- 主验证：CoC 8 点轨迹验证集上的 ADE/FDE。
	- 可选交叉验证：在 NAVSIM-Traj 验证集上再评测一次，用于和 SFT-VQA 做横向对比。
- 输出要求：除训练指标外，必须保留最终生成结果，便于回查格式错误样本。

### 7.3 统一评测要求

- 所有参与 ADE 评测的 reference label 必须先标准化到 8 个未来点。
- 模型输出如果无法被解析，或输出点数不等于 8，需要统计进 `valid_format_rate` 和 `waypoint_count_accuracy`。
- 最终实验汇报至少要给出以下对比：
	- Base Model
	- SFT-VQA
	- SFT-VQA-Mix
	- SFT-CoC
- 若做交叉评测，还需补充不同验证集上的泛化对比。

### 7.4 `swift_data/` 目录文件说明（当前 `run_swift.sh` 默认 base-start + `train_traj_first_steps=1000` 配置）

当前 `OUTPUT_DIR=/cache/output/qwen_vqa_mixing_from_base` 下的 `swift_data/` 是“数据准备缓存目录”。它同时服务三个目的：

- 为 ms-swift 训练阶段提供可直接读取的 `swift.*.jsonl` 数据集。
- 为 online generation eval / 训练后导出保留原始 JSONL 版本的数据。
- 为复现实验、核对采样比例、恢复训练和排查问题保留 split/manifest 元数据。

当前配置下各文件含义如下。

| 文件 | 当前记录数 | 格式 | 主要用途 | 主要使用阶段 | 当前运行中是否建议删除 |
| --- | ---: | --- | --- | --- | --- |
| `dataset_navsim_recogdrive_updated.singleturn_sft.eval.jsonl` | 1431 | 原始 JSONL，字段含 `id/image/conversations` | 固定 VQA eval split 的原始版本；训练结束后的导出评测会读取它 | mixed 阶段结束后的导出/复查 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.mix_vqa_component.train.jsonl` | 84938 | 原始 JSONL | 真实 1:1 混合时抽样后的 VQA 子集 | prepare 阶段产物，供 mixed train 组装与复查 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.mixed.split_manifest.json` | `train=169876, eval=1431` | JSON manifest | 记录当前 mixed 数据版本、比例、来源与样本数 | prepare / 复现 / 排查 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.mixed.swift.train.jsonl` | 169876 | Swift JSONL，字段含 `id/messages` | mixed 阶段真正传给 ms-swift 的训练集 | mixed 阶段训练 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.mixed.train.jsonl` | 169876 | 原始 JSONL | mixed 训练集的原始中间产物，便于核对具体样本 | prepare / 复查 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.swift.eval.jsonl` | 1431 | Swift JSONL | mixed 阶段传给 ms-swift 的 `val_dataset`，用于 eval loss / token_acc | mixed 阶段评估 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.vqa_component.split_manifest.json` | `train=714013, eval=1431` | JSON manifest | 记录原始 VQA 数据按 `::500` 固化后的 train/eval 划分 | prepare / 复现 / 排查 | 否 |
| `dataset_navsim_recogdrive_updated.singleturn_sft.vqa_component.train.jsonl` | 714013 | 原始 JSONL | 原始 VQA train split，全量保留供后续下采样或重组 | prepare / 复查 | 否 |
| `navsim_traj_85k.eval.trajectory_eval.eval.jsonl` | 171 | 原始 JSONL，assistant 已统一为 `trajectory:[(+x.xx,+y.yy),...]` | trajectory transfer generation eval 直接读取的 reference 集 | warmup 阶段与 mixed 阶段的轨迹 generation eval | 否 |
| `navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl` | 171 | Swift JSONL | warmup 阶段传给 ms-swift 的 `val_dataset` | 前 1000 step traj warmup 评估 | 否 |
| `navsim_traj_85k.eval.trajectory_eval_manifest.json` | `selected_records=171` | JSON manifest | 记录显式 trajectory eval JSONL 规范化后的输出位置与统计 | prepare / 复现 / 排查 | 否 |
| `navsim_traj_85k.train.mix_component.manifest.json` | `selected_vqa=84938, selected_traj=84938, mixed=169876` | JSON manifest | 记录真实 1:1 混合时 traj 组件的选样结果 | prepare / 复现 / 排查 | 否 |
| `navsim_traj_85k.train.mix_component.swift.train.jsonl` | 84938 | Swift JSONL | warmup 阶段真正传给 ms-swift 的 traj-only 训练集 | 前 1000 step traj warmup 训练 | 否 |
| `navsim_traj_85k.train.mix_component.train.jsonl` | 84938 | 原始 JSONL，assistant 为 `trajectory:[(+x.xx,+y.yy),...]` | warmup 训练集的原始中间产物，便于人工核对样本格式 | prepare / 复查 | 否 |
| `swift_fsdp_config.json` | - | JSON config | FSDP 配置兜底文件；当不用 DeepSpeed 而改走 FSDP full finetune 时可直接复用 | 备用配置 | 否 |

关于“是不是都必须保留”，当前结论如下：

- 从“正在运行的训练进程”角度，真正的热路径输入只有少数几个：
	- warmup 训练：`navsim_traj_85k.train.mix_component.swift.train.jsonl`
	- warmup 验证：`navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl`
	- trajectory generation eval：`navsim_traj_85k.eval.trajectory_eval.eval.jsonl`
	- mixed 训练切换后：`dataset_navsim_recogdrive_updated.singleturn_sft.mixed.swift.train.jsonl`
	- mixed 验证：`dataset_navsim_recogdrive_updated.singleturn_sft.swift.eval.jsonl`
- 但当前进程仍在运行，且 1000 step 后还会从 warmup 切到 mixed 阶段；此时删除任意 `swift_data/` 文件都不安全，也会增加后续 resume / 复查 / 重新 prepare 的不确定性。
- 因此本规范建议：运行中全部保留，不做清理。
- 若未来整个实验完全结束、且确认不再复现同一输出目录，可再考虑清理部分“可再生缓存/清单文件”，例如 `*.manifest.json`、`*.train.jsonl` 的原始中间产物，以及 `swift_fsdp_config.json`（仅在持续使用 DeepSpeed 时）。但这属于“跑完后的磁盘整理”，不应在训练进行中执行。
- `swift_data/` 现在带有 `prepared_data_signature`；若默认 system、trajectory assistant prefix 或 Swift JSONL schema 变化，prepare 阶段会自动判定旧缓存失效并重新生成。手动排查时仍可显式使用 `vqa_swift.py --prepare-only --force-prepare`。

warmup 阶段 train/eval 格式一致性的最终要求如下：

- `navsim_traj_85k.train.mix_component.train.jsonl` 与 `navsim_traj_85k.eval.trajectory_eval.eval.jsonl` 都必须使用相同的 prompt 模板。
- 二者 assistant label 都必须统一为 `trajectory:[(+x.xx,+y.yy),...]`。
- 不允许再出现“warmup train 用 `trajectory:[` 结构化前缀，而 warmup eval 仍保留旧裸 CSV”或“训练依赖默认 system、评测不补 system”的情况。
- 当前代码已经修复这一点：当显式传入 `TRAJECTORY_EVAL_JSONL_PATH` 时，会先规范化到 `swift_data/navsim_traj_85k.eval.trajectory_eval.eval.jsonl`，再生成对应的 swift eval 文件。
- 为了区分“训练集拟合失败”和“验证集泛化失败”，轨迹 warmup / traj / coc 运行应支持额外的小样本 train-side free-running generation eval；推荐通过 `TRAIN_GENERATION_EVAL_MAX_SAMPLES` 同时抽查已见训练样本。

当前运行的初步结果（用于 sanity check）如下：

- 当前 latest trajectory eval 已满足 `reference_valid_rate=1.0`，说明 reference 侧的 8 点轨迹格式已经被正确识别。
- 历史版本在 warmup 早期的典型失败样例是 `trajectory:1.`、`trajectory:2.` 等“整数前缀塌缩”；当前代码已通过显式 system 对齐和结构化 `trajectory:[(+00.00,+00.00),...]` 目标格式降低该风险，但仍需通过后续 checkpoint 验证 free-running generation 是否真正恢复完整 8 点输出。

### 7.5 模板对齐、结构化输出与维护约束

- `build_messages` 现在必须在样本缺失 system turn 时显式插入当前统一默认 system：`You are an autonomous driving planning model.`。
- VQA、traj warmup、mixed training、CoC train/eval、online generation eval、离线导出都必须复用同一条 `build_messages` 路径，保证 system prompt 和消息 schema 完全一致，不允许某个任务单独维护另一套模板拼接逻辑。
- 推理侧消息可保留多模态 `user.content` list；但训练写入 `swift.*.jsonl` 时，所有 `messages[].content` 都必须是纯字符串，并把媒体提升到顶层 `images` / `videos` 字段。否则 `datasets` / ms-swift 会在 dataloader 阶段因 `content` 列类型不一致而报错。
- 进入 Hugging Face / Qwen `apply_chat_template` 的 generation 路径前，需要把字符串形式的 `system` / `assistant` message 适配回 text-block list；这是后端输入适配，不能改变消息文本本身。
- CoC / planning generation eval 应从 `coc:` 继续生成，trajectory-only generation eval 应从 `trajectory:[(` 继续生成；这两个 assistant continuation prefix 都属于“与训练标签首 token 对齐”的推理约束，不允许退回到空 assistant 续写。
- trajectory-only generation eval 与相关 probe 脚本必须从 `trajectory:[(` 继续生成，而不是只续写到 `trajectory:` 或 `trajectory:[`。
- 当前 `run_swift.sh` / `vqa_swift.py` 额外支持可选的 `TRAIN_GENERATION_EVAL_MAX_SAMPLES`：
	- `run_swift_lora.sh` 默认把 `TASK_NAME` 设为 `traj`，并把 `TRAIN_SPLIT_PATH`/`EVAL_SPLIT_PATH` 指向官方 traj train/eval 文件，优先用于验证 LoRA 是否先在 traj 任务上学会稳定 free-running 结构化输出。
	- `TASK_NAME=traj` 时在 train split 上记录 `task_train_fit`
	- `TASK_NAME=coc` 时在 train split 上记录 `task_train_fit`
	- `TASK_NAME=vqa` 且存在 traj warmup 数据时，在 traj warmup train split 上记录 `trajectory_train_fit`
	用于判断模型是否至少能在已见样本上 free-run 出可解析结果。
- 新的训练标签、显式 trajectory eval reference、warmup traj-only 数据和 mixed traj component 数据都必须统一为 `trajectory:[(+x.xx,+y.yy),...]`。
- `qwen_sft/metrics/metric.py` 与 `qwen_VQA/vqa_swift.py` 的 trajectory parser 需要保持对旧裸 CSV 的向后兼容，但该兼容层仅用于历史产物分析，不能反向成为新的数据写出格式。
- 这个仓库中任何涉及数据格式、训练/推理模板、算法逻辑或 debug 流程的修改，都必须在同一次工作中同步更新对应的 `specification.md`，否则视为变更未完成。

## 8. 验收标准

- 已生成最终可用的 train/val JSONL，且包含清晰的数据版本说明。
- NAVSIM-ReCogDrive 已成功从多轮转换为单轮，样本格式可直接用于当前训练数据加载器。
- NAVSIM-Traj 和 CoC 的验证集划分固定且可复现，不存在训练/验证重叠。
- 所有用于轨迹训练和评测的样本都满足“未来 4s、8 个点”的统一要求。
- 训练脚本能够直接基于固定 train/val 数据运行，不再依赖训练时随机切分。
- 评测脚本能够稳定输出 ADE，并同时输出 FDE 和格式相关指标。
- 最终至少形成一份实验结果汇总，能够对比 SFT-VQA、SFT-CoC 与 base model 的性能差异。

## 9. 已确认事项

- 已确认 1：SFT-VQA 采用 NAVSIM-ReCogDrive 为主数据，并混合一部分 NAVSIM-Traj 训练样本；混合比例使用 `mixing_ratio=VQA:Traj` 表示，且混入样本必须严格来自去除 `::500` 验证子集后的 traj train 候选集。
- 已确认 2：当前版本验证集固定采用样本级 `::500` 采样；如果后续担心场景泄漏，再另行评估 scene-level 固定划分，但本版规范先按 `::500` 执行并固化 split 清单。
- 已确认 3：最终汇报保留全部指标和关键信息，至少包括 ADE、FDE、格式有效率、8 点命中率、运行配置、checkpoint、generations、split manifest、数据版本与 `mixing_ratio`。

## wandb & protobuf versions

pip uninstall -y wandb protobuf
rm -rf ~/.cache/wandb

pip install wandb==0.22.2 protobuf==3.20.3