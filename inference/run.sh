#!/usr/bin/env bash
set -e

cd /home/ma-user/work/qwen_VQA/inference

CONDA_RUN="/modelarts/authoring/notebook-conda/bin/conda run -p /home/ma-user/work/qwen_VQA/.venv/autodriving --no-capture-output"
MODEL_PATH="${MODEL_PATH:-/cache/output/qwen_coc_new_run/checkpoint-550}"
DATASET_PATH="${DATASET_PATH:-/cache/output/qwen_vqa_after_train_traj/swift_data/navsim_traj_85k.eval.trajectory_eval.swift.eval.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/ma-user/work/qwen_VQA/output/infer_fast}"
N_SAMPLES="${N_SAMPLES:-10}"
QUANT_MODEL_PATH="${QUANT_MODEL_PATH:-/cache/output/qwen_coc_new_run/checkpoint-550-w8a16-fakequant}"

COMMON_ARGS=(
	--model-path "${MODEL_PATH}"
	--dataset-path "${DATASET_PATH}"
	--n-samples "${N_SAMPLES}"
	--max-new-tokens 256
	--device npu
)

${CONDA_RUN} python infer_fast.py \
	"${COMMON_ARGS[@]}" \
	--disable-image-token-compression \
	--output-path "${OUTPUT_DIR}/single_sample_result_before_edit.json"

${CONDA_RUN} python infer_fast.py \
	"${COMMON_ARGS[@]}" \
	--image-token-k 1000 \
	--output-path "${OUTPUT_DIR}/single_sample_result.json"

${CONDA_RUN} python infer_vllm.py \
	--model-path "${MODEL_PATH}" \
	--dataset-path "${DATASET_PATH}" \
	--n-samples "${N_SAMPLES}" \
	--max-new-tokens 256 \
	--device npu \
	--output-path "${OUTPUT_DIR}/single_sample_result_vllm.json"

if [ ! -f "${QUANT_MODEL_PATH}/simple_quant_metadata.json" ]; then
	${CONDA_RUN} python quantize_checkpoint_simple.py \
		--source-model-path "${MODEL_PATH}" \
		--output-model-path "${QUANT_MODEL_PATH}"
fi

${CONDA_RUN} python infer_fast.py \
	--model-path "${QUANT_MODEL_PATH}" \
	--dataset-path "${DATASET_PATH}" \
	--n-samples "${N_SAMPLES}" \
	--max-new-tokens 256 \
	--device npu \
	--disable-image-token-compression \
	--output-path "${OUTPUT_DIR}/single_sample_result_quantized.json"
