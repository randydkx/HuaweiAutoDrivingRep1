import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_SWEEP_JSON = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/coc_image_token_k_sweep.json")
DEFAULT_OUTPUT_PNG = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/coc_k_timing_breakdown_explained.png")
DEFAULT_OUTPUT_MD = Path("/home/ma-user/work/qwen_VQA/output/infer_fast/coc_k1100_case_study.md")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Analyze the COC image-token K sweep and explain the K=1100 behavior.")
	parser.add_argument("--sweep-json", default=str(DEFAULT_SWEEP_JSON), help="Merged COC sweep JSON path.")
	parser.add_argument("--output-png", default=str(DEFAULT_OUTPUT_PNG), help="Output PNG path.")
	parser.add_argument("--output-md", default=str(DEFAULT_OUTPUT_MD), help="Output markdown path.")
	return parser.parse_args()


def load_sweep(path: Path) -> Dict[str, Any]:
	with path.open("r", encoding="utf-8") as handle:
		return json.load(handle)


def normalize_summary_row(config: Dict[str, Any]) -> Dict[str, Any]:
	summary = config.get("summary", {})
	avg_generate = float(summary.get("avg_generate_elapsed_seconds") or 0.0)
	visual = float(summary.get("avg_visual_encoder_elapsed_seconds") or 0.0)
	kmeans = float(summary.get("avg_kmeans_elapsed_seconds") or 0.0)
	seq_comp = float(summary.get("avg_sequence_compression_elapsed_seconds") or 0.0)
	prefill = float(summary.get("avg_language_model_prefill_elapsed_seconds") or 0.0)
	decode = float(summary.get("avg_language_model_decode_elapsed_seconds") or 0.0)
	accounted = visual + kmeans + seq_comp + prefill + decode
	return {
		"k": int(config["image_token_k"]),
		"ade": config.get("ade"),
		"sample_count": int(summary.get("sample_count") or 0),
		"prediction_valid_count": int(summary.get("prediction_valid_count") or 0),
		"scored_pair_count": int(summary.get("scored_pair_count") or 0),
		"valid_format_rate": float(summary.get("valid_format_rate") or 0.0),
		"avg_generate_seconds": avg_generate,
		"avg_generated_tokens": float(summary.get("avg_generated_token_count") or 0.0),
		"avg_inference_prompt_tokens": float(summary.get("avg_inference_prompt_token_count") or 0.0),
		"avg_visual_encoder_seconds": visual,
		"avg_kmeans_seconds": kmeans,
		"avg_sequence_compression_seconds": seq_comp,
		"avg_lm_prefill_seconds": prefill,
		"avg_lm_decode_seconds": decode,
		"avg_other_generate_seconds": max(avg_generate - accounted, 0.0),
	}


def choose_success_case(by_k: Dict[int, Dict[str, Any]]) -> Optional[int]:
	best_index = None
	best_ade = None
	for sample_index, sample in enumerate(by_k[1100]["samples"]):
		if not sample["trajectory_metrics"]["prediction_format_valid"]:
			continue
		ade = sample.get("ade")
		if ade is None:
			continue
		if best_ade is None or float(ade) < best_ade:
			best_ade = float(ade)
			best_index = sample_index
	return best_index


def choose_failure_case(by_k: Dict[int, Dict[str, Any]]) -> Optional[int]:
	best_index = None
	best_score = None
	for sample_index, sample_1100 in enumerate(by_k[1100]["samples"]):
		sample_1000 = by_k[1000]["samples"][sample_index]
		if sample_1100["trajectory_metrics"]["prediction_format_valid"]:
			continue
		if not sample_1000["trajectory_metrics"]["prediction_format_valid"]:
			continue
		score = (
			int(sample_1100.get("generated_token_count") or 0),
			-(float(sample_1000.get("ade") or 999.0)),
		)
		if best_score is None or score < best_score:
			best_score = score
			best_index = sample_index
	return best_index


def format_case_block(title: str, sample_index: int, by_k: Dict[int, Dict[str, Any]], ks: List[int]) -> List[str]:
	lines = [f"## {title}", f"", f"- Sample index: `{sample_index}`", f"- Sample id: `{by_k[ks[0]]['samples'][sample_index]['id']}`", ""]
	for k in ks:
		sample = by_k[k]["samples"][sample_index]
		trajectory_metrics = sample["trajectory_metrics"]
		lines.extend(
			[
				f"### K={k}",
				"",
				f"- generated_token_count: `{sample.get('generated_token_count')}`",
				f"- valid_format: `{trajectory_metrics.get('prediction_format_valid')}`",
				f"- ADE: `{sample.get('ade')}`",
				"",
				"```text",
				str(sample.get("generated_text") or ""),
				"```",
				"",
			]
		)
	return lines


def write_case_study(output_md: Path, rows: List[Dict[str, Any]], by_k: Dict[int, Dict[str, Any]]) -> None:
	output_md.parent.mkdir(parents=True, exist_ok=True)
	row_1000 = next(row for row in rows if row["k"] == 1000)
	row_1100 = next(row for row in rows if row["k"] == 1100)
	success_index = choose_success_case(by_k)
	failure_index = choose_failure_case(by_k)

	lines = [
		"# COC K Sweep Case Study",
		"",
		"## Headline",
		"",
		f"- `K=1100` is fast mainly because its average generated tokens drop from `{row_1000['avg_generated_tokens']:.1f}` to `{row_1100['avg_generated_tokens']:.1f}`.",
		f"- But `K=1100` only has `{row_1100['prediction_valid_count']}/{row_1100['sample_count']}` valid trajectory outputs, while `K=1000` has `{row_1000['prediction_valid_count']}/{row_1000['sample_count']}`.",
		f"- So `K=1100`'s reported ADE `{row_1100['ade']:.4f}` is computed only on the surviving valid subset, not on all 10 samples.",
		"",
		"## Why K=1100 Looks So Good",
		"",
		"- The timing gain is dominated by shorter decode, not by prefill alone.",
		"- Once many samples collapse to very short invalid outputs such as only `coc`, decode cost drops sharply.",
		"- Those invalid samples are excluded from ADE, so the remaining 2 valid samples can still produce a very low average ADE.",
		"",
	]

	if success_index is not None:
		lines.extend(format_case_block("Representative Success Case", success_index, by_k, [10, 1000, 1100]))
	if failure_index is not None:
		lines.extend(format_case_block("Representative Failure Case", failure_index, by_k, [10, 1000, 1100]))

	output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_analysis(rows: List[Dict[str, Any]], output_png: Path) -> None:
	output_png.parent.mkdir(parents=True, exist_ok=True)
	plt.style.use("seaborn-v0_8-whitegrid")
	fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=180)
	k_values = np.array([row["k"] for row in rows], dtype=float)

	ax = axes[0, 0]
	components = [
		("visual encoder", np.array([row["avg_visual_encoder_seconds"] for row in rows]), "#4C78A8"),
		("k-means", np.array([row["avg_kmeans_seconds"] for row in rows]), "#F58518"),
		("seq compression", np.array([row["avg_sequence_compression_seconds"] for row in rows]), "#54A24B"),
		("LM prefill", np.array([row["avg_lm_prefill_seconds"] for row in rows]), "#E45756"),
		("LM decode", np.array([row["avg_lm_decode_seconds"] for row in rows]), "#B279A2"),
		("other", np.array([row["avg_other_generate_seconds"] for row in rows]), "#9D755D"),
	]
	stack_values = [item[1] for item in components]
	stack_labels = [item[0] for item in components]
	stack_colors = [item[2] for item in components]
	ax.stackplot(k_values, stack_values, labels=stack_labels, colors=stack_colors, alpha=0.9)
	ax.plot(k_values, [row["avg_generate_seconds"] for row in rows], color="black", linewidth=2, marker="o", label="generate total")
	ax.axvline(1100, color="#333333", linestyle="--", linewidth=1)
	ax.set_title("Generate Time Breakdown")
	ax.set_ylabel("Seconds")
	ax.legend(loc="upper left", ncol=2, fontsize=8)

	ax = axes[0, 1]
	ax.plot(k_values, [row["avg_generated_tokens"] for row in rows], marker="o", linewidth=2, color="#1f77b4", label="generated tokens")
	ax.plot(k_values, [row["avg_inference_prompt_tokens"] for row in rows], marker="o", linewidth=2, color="#ff7f0e", label="inference prompt tokens")
	ax.axvline(1100, color="#333333", linestyle="--", linewidth=1)
	ax.set_title("Token Counts")
	ax.set_ylabel("Tokens")
	ax.legend(loc="upper left")

	ax = axes[1, 0]
	ax.plot(k_values, [row["valid_format_rate"] for row in rows], marker="o", linewidth=2, color="#2ca02c", label="valid format rate")
	ax.plot(
		k_values,
		[row["scored_pair_count"] / row["sample_count"] if row["sample_count"] else 0.0 for row in rows],
		marker="o",
		linewidth=2,
		color="#d62728",
		label="scored pair rate",
	)
	ax.axvline(1100, color="#333333", linestyle="--", linewidth=1)
	ax.set_title("Validity")
	ax.set_ylabel("Rate")
	ax.set_ylim(-0.05, 1.05)
	ax.legend(loc="upper right")

	ax = axes[1, 1]
	ade_values = np.array([np.nan if row["ade"] is None else float(row["ade"]) for row in rows], dtype=float)
	ax.plot(k_values, ade_values, marker="o", linewidth=2, color="#9467bd")
	ax.axvline(1100, color="#333333", linestyle="--", linewidth=1)
	ax.set_title("ADE on Valid Samples Only")
	ax.set_ylabel("ADE")
	ax.annotate(
		"K=1100:\nlow ADE but only 2/10 valid",
		xy=(1100, ade_values[[row["k"] for row in rows].index(1100)]),
		xytext=(1280, np.nanmax(ade_values) * 0.55),
		arrowprops={"arrowstyle": "->", "color": "#333333"},
		fontsize=9,
	)

	for ax in axes.flat:
		ax.set_xlabel("K")

	fig.suptitle("COC Image-Token K Sweep: Timing Breakdown and K=1100 Interpretation", fontsize=15)
	fig.tight_layout(rect=(0, 0, 1, 0.97))
	fig.savefig(output_png, bbox_inches="tight")
	plt.close(fig)


def main() -> None:
	args = parse_args()
	sweep = load_sweep(Path(args.sweep_json).expanduser())
	rows = sorted((normalize_summary_row(item) for item in sweep["configs"]), key=lambda row: row["k"])
	by_k = {int(item["image_token_k"]): item for item in sweep["configs"]}
	plot_analysis(rows, Path(args.output_png).expanduser())
	write_case_study(Path(args.output_md).expanduser(), rows, by_k)
	print(json.dumps({"status": "ok", "output_png": str(args.output_png), "output_md": str(args.output_md)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
	main()
