# Qwen2.5-VL Acceleration Results on COC

## Experiment Setup

- Model: `/cache/output/qwen_coc_new_run/checkpoint-550`
- COC eval dataset: `/cache/output/qwen_coc_new_run/swift_data/navsim_coc_42106_updated.eval.jsonl`
- Samples per main comparison: `n_samples=10`
- Runtime env: `/home/ma-user/work/qwen_VQA/.venv/autodriving`
- Hardware: Ascend NPU x8

## Metric Definitions

- `ADE`: trajectory average displacement error
- `avg_generate_seconds`: pure `model.generate` or `vLLM generate` wall time, excluding preprocessing and postprocessing
- `avg_sample_wall_seconds`: end-to-end single-sample wall time, including preprocessing
- `resident reserved memory`:
  - HF path: average `baseline_memory_reserved_mb` before each generate call
  - vLLM path: estimated from engine log `total memory - available memory` after engine init
- `extra peak reserved during generate`:
  - HF path: average `avg_peak_memory_reserved_delta_mb`
  - vLLM path: not reported, because the engine runs in a separate worker process

## Main Comparison

| Strategy | ADE | avg_generate_seconds | avg_sample_wall_seconds | resident reserved memory | extra peak reserved during generate | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full tokens baseline | 1.7752 | 7.1089 | 7.6607 | 15.74 GiB | 1.23 GiB | HF reference result |
| K-means pruning `K=1000` | 1.4715 | 7.7897 | 8.3349 | 15.74 GiB | 0.99 GiB | HF path; ADE improves, but latency does not |
| vLLM | 1.2914 | 3.3774 | 3.5340 | 25.64 GiB | N/A | Current best end-to-end latency on COC |
| vLLM + pruning `K=1000` | 1.2793 | 2.7762 | 5.0296 | 25.58 GiB | N/A | Prompt tokens drop sharply; pure generate is faster than plain vLLM |
| vLLM + pruning `K=1000` + fakequant checkpoint | 1.2252 | 2.7896 | 5.0955 | 25.58 GiB | N/A | Joint test of all three ideas on vLLM path |
| W8A16 weight-only INT8 | 1.7033 | 8.1065 | 8.6428 | 9.02 GiB | 1.17 GiB | True runtime NPU weight-only quantization on HF path |

## Combined Strategy Notes

### `vLLM + pruning` is now actually active

- Plain vLLM average prompt tokens: `2901.7`
- `vLLM + pruning K=1000` average prompt tokens: `1210.7`
- Token count reduction versus plain vLLM: about `58.3%`
- Pure generate time improves from `3.3774s` to `2.7762s`, about `17.8%` faster

### Why end-to-end wall time gets worse than plain vLLM

- The current COC implementation uses external image embedding precompute plus selected-index reconstruction before handing the request to vLLM
- That adds about `2.2509s` preprocessing per sample on the patched `vLLM + pruning` path
- So:
  - pure decode is faster
  - end-to-end wall time is slower than plain vLLM
  - but it is still faster than the HF full-token baseline

### What the quantized vLLM result really means

- The HF-side `W8A16 weight-only INT8` result is a true runtime NPU quantization path implemented by replacing Linear layers with the module in [npu_weight_only_quant.py](/home/ma-user/work/qwen_VQA/inference/npu_weight_only_quant.py)
- The `vLLM + pruning + fakequant checkpoint` run uses the checkpoint at `/cache/output/qwen_coc_new_run/checkpoint-550-w8a16-fakequant`
- This fakequant checkpoint is useful for a joint capability test with vLLM, but it is not the same as the HF runtime `W8A16` kernel path
- That is why its vLLM engine memory stays around `25.58 GiB` instead of dropping to the HF runtime quantization level

## Practical Conclusion

- If your target is minimum end-to-end latency on the current COC setup, plain `vLLM` is still the best choice at `3.5340s` average sample wall time
- If your target is lower decoder cost or shorter multimodal prompt length, `vLLM + pruning K=1000` is now verified and effective
- If your target is minimum memory, the best current option is still HF runtime `W8A16 weight-only INT8` at about `9.02 GiB`
- If you insist on using all three ideas together on the current codebase, the verified result is `vLLM + pruning K=1000 + fakequant checkpoint`, with:
  - `ADE = 1.2252`
  - `avg_generate_seconds = 2.7896`
  - `avg_sample_wall_seconds = 5.0955`
  - `resident reserved memory = 25.58 GiB`

## Files

- HF full baseline: [coc_full_tokens.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_full_tokens.json)
- HF pruning `K=1000`: [coc_k1000.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_k1000.json)
- HF runtime W8A16: [coc_w8a16_weight_only.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_w8a16_weight_only.json)
- Plain vLLM: [coc_vllm.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm.json)
- Plain vLLM log: [coc_vllm.log](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm.log)
- vLLM + pruning `K=1000`: [coc_vllm_k1000_precomputed.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm_k1000_precomputed.json)
- vLLM + pruning `K=1000` log: [coc_vllm_k1000_precomputed.log](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm_k1000_precomputed.log)
- vLLM + pruning `K=1000` + fakequant checkpoint: [coc_vllm_k1000_precomputed_fakequant.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm_k1000_precomputed_fakequant.json)
- vLLM + pruning `K=1000` + fakequant checkpoint log: [coc_vllm_k1000_precomputed_fakequant.log](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_vllm_k1000_precomputed_fakequant.log)

## Image Token Pruning Sweep

### Generated Artifacts

- Merged sweep JSON: [coc_image_token_k_sweep.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_image_token_k_sweep.json)
- Single-card shortlist JSON: [coc_image_token_k_shortlist_singlecard.json](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_image_token_k_shortlist_singlecard.json)
- Summary CSV: [coc_image_token_k_sweep_summary.csv](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_image_token_k_sweep_summary.csv)
- Plot PNG: [coc_image_token_k_sweep.png](/home/ma-user/work/qwen_VQA/output/infer_fast/coc_image_token_k_sweep.png)

### HF Sweep Highlights

- K values: `10, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000`
- Best shortlist point in the earlier HF sweep: `K=1100`
- Same-card verification for the HF path:

| K | ADE | avg_generate_seconds | extra peak reserved during generate |
| ---: | ---: | ---: | ---: |
| 700 | 0.5511 | 5.2358 | 1.04 GiB |
| 1000 | 1.4715 | 7.8670 | 0.99 GiB |
| 1100 | 0.2879 | 5.1546 | 0.99 GiB |

The HF sweep still says `K=1100` is the stronger pruning point on COC. The new work in this round specifically verifies that the `vLLM + pruning` path is also working correctly on Ascend, and the joint vLLM experiments reported above were run with `K=1000`.
