# Qwen2.5-VL Acceleration Results

## Experiment Setup

- Model: `/cache/output/qwen_coc_new_run/checkpoint-550`
- Dataset: `/cache/output/qwen_vqa_after_train_traj/swift_data/navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl`
- Samples per main comparison: `n_samples=10`
- Runtime env: `/home/ma-user/work/qwen_VQA/.venv/autodriving`
- Hardware: Ascend NPU x8
- Main metrics:
  - `ADE` / `FDE`: trajectory quality
  - `avg_generate_seconds`: model generate wall time, excludes preprocessing/postprocessing

## Strategy Summary

### 1. Full Tokens Baseline

No image-token pruning, no runtime quantization, standard HF generation path.

### 2. K-Means Image Token Pruning

After Qwen2.5-VL visual encoder and spatial merge, image tokens are clustered by k-means and only `K` representative tokens are kept. This reduces the visual token sequence length before feeding the language model.

### 3. vLLM on Ascend

Use `vllm==0.10.2` + `vllm-ascend==0.10.2rc1` to run the same checkpoint on NPU. This has a heavy cold start because of graph capture / engine initialization, but steady-state generation is much faster.

### 4. Fake Quant / Dequant Checkpoint

Offline symmetric per-channel INT8 fake quantization of weights, then dequantized back to floating point and saved as a normal HF checkpoint. This is mainly a capability perturbation test, not a true runtime acceleration path.

### 5. W8A16 Weight-Only Runtime Quantization

Implemented in [`npu_weight_only_quant.py`](/home/ma-user/work/qwen_VQA/inference/npu_weight_only_quant.py). Linear layers are replaced by per-output-channel symmetric INT8 weight-only modules; activations stay BF16/FP16. On NPU, the path calls `torch_npu.npu_weight_quant_batchmatmul`.

## Main Comparison

| Strategy | Type | ADE | FDE | avg_generate_seconds | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| Full tokens | Baseline | 3.3023 | 6.0078 | 6.1091 | Reference result |
| K-means pruning (`K=1000`) | Runtime compression | 3.2287 | 5.9276 | 6.7383 | Better ADE/FDE than baseline in this 10-sample run, but slower |
| vLLM (10-sample average) | Runtime engine | 3.4574 | 6.3740 | 3.0121 | Includes one slow first request |
| vLLM (exclude first request) | Runtime engine | - | - | 2.3773 | Better reflects steady-state generation |
| Fake quant/dequant checkpoint | Offline fake quant | 3.3373 | 6.1515 | 6.0190 | Slight quality drop, no real speed gain expected |
| W8A16 weight-only INT8 | Runtime quantization | 3.2639 | 5.9079 | 7.0679 | Better quality than baseline here, but slower on current kernel path |

## Quantization Details

### Fake Quant / Dequant

- Output file: `/home/ma-user/work/qwen_VQA/output/infer_fast/single_sample_result_quantized.json`
- Nature: capability test only
- Observation:
  - Quality slightly degrades vs baseline
  - Runtime is close to baseline

### W8A16 Weight-Only Runtime Quantization

- Output file: `/home/ma-user/work/qwen_VQA/output/infer_fast/single_sample_result_w8a16_weight_only.json`
- Replaced `358` Linear layers
- Skipped `1` layer: `lm_head`
- Estimated storage:
  - BF16 equivalent: `14.40 GB`
  - INT8 weight-only package: `7.21 GB`
  - Approximate storage reduction: about `50%`
- Observation:
  - Quality stayed competitive: `ADE 3.2639`, `FDE 5.9079`
  - Current runtime path is slower than baseline, so this implementation is presently a memory-saving path rather than a speedup path

## K Sweep

### Files

- Merged JSON: [`image_token_k_sweep.json`](/home/ma-user/work/qwen_VQA/output/infer_fast/image_token_k_sweep.json)
- Summary CSV: [`image_token_k_sweep_summary.csv`](/home/ma-user/work/qwen_VQA/output/infer_fast/image_token_k_sweep_summary.csv)
- Plot PNG: [`image_token_k_sweep.png`](/home/ma-user/work/qwen_VQA/output/infer_fast/image_token_k_sweep.png)
- Notebook: [`plot.ipynb`](/home/ma-user/work/qwen_VQA/inference/plot.ipynb)

### How It Was Run

- Used all 8 NPUs in parallel
- K values:
  - `10, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000`
- Each worker warmed up once with `K=1000`
- Each K used `10` samples

### Important Note

Because this sweep was parallelized across 8 cards, different `K` values were measured on different NPUs. That makes the sweep much faster to complete, but it also means there can be inter-card runtime variance. So:

- the curve is valid as a fast screening result
- the best point in this run is `K=700`
- if you want the final strict timing optimum, rerun a shortlist like `K=600,700,800,1000` on the same single NPU

### Sweep Highlights

- Best time in this run:
  - `K=700`
  - `avg_generate_seconds = 4.5639`
  - `ADE = 3.0670`
  - `FDE = 5.7375`
- Best quality in this run:
  - `ADE` best: `K=700`
  - `FDE` best: `K=700`
- Existing single-card reference point:
  - `K=1000`
  - `avg_generate_seconds = 6.7383`
  - `ADE = 3.2287`
  - `FDE = 5.9276`

### Full K Table

| K | avg_generate_seconds | avg_kmeans_seconds | avg_lm_prefill_seconds | avg_lm_decode_seconds | ADE | FDE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 6.2051 | 0.0242 | 0.0591 | 4.8756 | 3.2939 | 6.0809 |
| 50 | 6.0265 | 0.0578 | 0.0561 | 4.6802 | 3.2937 | 6.0578 |
| 100 | 6.2257 | 0.0960 | 0.0577 | 4.8155 | 3.2983 | 6.0842 |
| 150 | 6.2445 | 0.1325 | 0.0577 | 4.8181 | 3.3545 | 6.2294 |
| 200 | 6.2112 | 0.1726 | 0.0591 | 4.7576 | 3.2822 | 6.0537 |
| 300 | 6.2659 | 0.2443 | 0.0568 | 4.7530 | 3.3042 | 6.0755 |
| 400 | 6.4751 | 0.3289 | 0.0590 | 4.8486 | 3.3335 | 6.1620 |
| 500 | 6.4413 | 0.4075 | 0.0618 | 4.7429 | 3.3316 | 6.1648 |
| 600 | 6.5693 | 0.4664 | 0.0689 | 4.7941 | 3.3143 | 6.1201 |
| 700 | 4.5639 | 0.5520 | 0.0792 | 2.8006 | 3.0670 | 5.7375 |
| 800 | 6.7566 | 0.6225 | 0.0776 | 4.8060 | 3.3122 | 6.1200 |
| 900 | 6.9589 | 0.7162 | 0.0902 | 4.9089 | 3.2927 | 6.0483 |
| 1000 | 6.7113 | 0.7724 | 0.0942 | 4.6287 | 3.2287 | 5.9276 |
| 1100 | 6.7895 | 0.8308 | 0.1017 | 4.6528 | 3.3128 | 6.0787 |
| 1200 | 7.1722 | 0.9143 | 0.1040 | 4.9084 | 3.3322 | 6.1756 |
| 1300 | 7.1089 | 1.0149 | 0.1078 | 4.7641 | 3.3181 | 6.1152 |
| 1400 | 8.8633 | 1.0508 | 0.1444 | 6.3439 | 3.2606 | 5.9588 |
| 1500 | 8.7280 | 1.2954 | 0.1423 | 6.0555 | 3.2458 | 5.8928 |
| 1600 | 9.0303 | 1.3147 | 0.1476 | 6.2466 | 3.2499 | 5.9094 |
| 1700 | 9.0825 | 1.4139 | 0.1418 | 6.2148 | 3.3330 | 6.1983 |
| 1800 | 9.2965 | 1.4465 | 0.1558 | 6.3971 | 3.3250 | 6.1543 |
| 1900 | 8.9741 | 1.5337 | 0.1471 | 6.0263 | 3.2552 | 5.9117 |
| 2000 | 9.3976 | 1.6362 | 0.1540 | 6.3015 | 3.2870 | 6.0287 |

## Takeaways

1. `vLLM` is the strongest speedup path right now if you care about steady-state generation speed on NPU. Cold start is very heavy, but after warmup it is much faster than the HF baseline.
2. The current `K=1000` pruning implementation does not give a clean speedup in the existing single-card comparison, even though it slightly improves ADE/FDE in this 10-sample run.
3. The 8-card parallel sweep suggests `K=700` is the most promising point in this run, both for time and quality, but this should be treated as a candidate because different K values were measured on different NPUs.
4. `Fake quant/dequant` is useful for checking robustness, but not a real acceleration method.
5. `W8A16 weight-only INT8` currently behaves like a memory-saving experiment, not a speedup path. The good news is that quality remains reasonably stable.
