import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Plot K-sweep timing and ADE curves from a sweep JSON.")
	parser.add_argument("--input-json", required=True, help="Merged sweep JSON produced by parallel_sweep_image_token_k.py.")
	parser.add_argument("--output-csv", required=True, help="CSV summary output path.")
	parser.add_argument("--output-png", required=True, help="PNG plot output path.")
	parser.add_argument("--title", default="Image Token K Sweep", help="Plot title.")
	return parser.parse_args()


def load_rows(input_json: Path) -> List[Dict[str, Any]]:
	with input_json.open("r", encoding="utf-8") as handle:
		payload = json.load(handle)
	rows = []
	for item in payload.get("configs", []):
		summary = item.get("summary", {})
		rows.append(
			{
				"k": int(item["image_token_k"]),
				"avg_generate_seconds": summary.get("avg_generate_elapsed_seconds"),
				"ade": summary.get("trajectory_ade"),
				"avg_peak_memory_allocated_delta_mb": summary.get("avg_peak_memory_allocated_delta_mb"),
				"avg_peak_memory_reserved_delta_mb": summary.get("avg_peak_memory_reserved_delta_mb"),
			}
		)
	rows.sort(key=lambda row: row["k"])
	return rows


def write_csv(rows: List[Dict[str, Any]], output_csv: Path) -> None:
	output_csv.parent.mkdir(parents=True, exist_ok=True)
	with output_csv.open("w", encoding="utf-8", newline="") as handle:
		writer = csv.DictWriter(
			handle,
			fieldnames=[
				"k",
				"avg_generate_seconds",
				"ade",
				"avg_peak_memory_allocated_delta_mb",
				"avg_peak_memory_reserved_delta_mb",
			],
		)
		writer.writeheader()
		writer.writerows(rows)


def plot_rows(rows: List[Dict[str, Any]], output_png: Path, title: str) -> None:
	if not rows:
		raise ValueError("No rows found in sweep JSON.")
	k_values = [row["k"] for row in rows]
	timing_values = [row["avg_generate_seconds"] for row in rows]
	ade_values = [row["ade"] for row in rows]
	best_time_row = min(rows, key=lambda row: row["avg_generate_seconds"])
	best_ade_row = min(rows, key=lambda row: row["ade"])

	plt.style.use("seaborn-v0_8-whitegrid")
	fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

	axes[0].plot(k_values, timing_values, marker="o", linewidth=2, color="#1f77b4")
	axes[0].scatter([best_time_row["k"]], [best_time_row["avg_generate_seconds"]], color="#d62728", s=80)
	axes[0].annotate(
		f"best time: K={best_time_row['k']}, {best_time_row['avg_generate_seconds']:.3f}s",
		xy=(best_time_row["k"], best_time_row["avg_generate_seconds"]),
		xytext=(10, 10),
		textcoords="offset points",
	)
	axes[0].set_ylabel("Avg Generate Seconds")
	axes[0].set_title(title)

	axes[1].plot(k_values, ade_values, marker="o", linewidth=2, color="#2ca02c")
	axes[1].scatter([best_ade_row["k"]], [best_ade_row["ade"]], color="#d62728", s=80)
	axes[1].annotate(
		f"best ADE: K={best_ade_row['k']}, {best_ade_row['ade']:.3f}",
		xy=(best_ade_row["k"], best_ade_row["ade"]),
		xytext=(10, 10),
		textcoords="offset points",
	)
	axes[1].set_xlabel("Image Token K")
	axes[1].set_ylabel("ADE")

	fig.tight_layout()
	output_png.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_png, dpi=200, bbox_inches="tight")
	plt.close(fig)


def main() -> None:
	args = parse_args()
	input_json = Path(args.input_json).expanduser()
	output_csv = Path(args.output_csv).expanduser()
	output_png = Path(args.output_png).expanduser()
	rows = load_rows(input_json)
	write_csv(rows, output_csv)
	plot_rows(rows, output_png, args.title)
	print(json.dumps({"status": "ok", "rows": len(rows), "output_csv": str(output_csv), "output_png": str(output_png)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
	main()
