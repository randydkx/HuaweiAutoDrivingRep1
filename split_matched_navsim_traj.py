import argparse
import json
from pathlib import Path
from typing import Dict


DEFAULT_INPUT_JSONL = "/home/ma-user/work/data/navsim_traj_85k.jsonl"
DEFAULT_TRAIN_JSONL = "/home/ma-user/work/data/navsim_traj_85k.train.jsonl"
DEFAULT_EVAL_JSONL = "/home/ma-user/work/data/navsim_traj_85k.eval.jsonl"
DEFAULT_MANIFEST_JSON = "/home/ma-user/work/data/navsim_traj_85k.split_manifest.json"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Split navsim_traj_85k.jsonl by fixed interval.")
	parser.add_argument("--input-jsonl", default=DEFAULT_INPUT_JSONL)
	parser.add_argument("--train-jsonl", default=DEFAULT_TRAIN_JSONL)
	parser.add_argument("--eval-jsonl", default=DEFAULT_EVAL_JSONL)
	parser.add_argument("--manifest-json", default=DEFAULT_MANIFEST_JSON)
	parser.add_argument("--split-interval", type=int, default=500)
	return parser.parse_args()


def write_json(path: Path, payload: Dict) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(payload, handle, ensure_ascii=False, indent=2)
		handle.write("\n")


def main() -> None:
	args = parse_args()
	if args.split_interval <= 1:
		raise ValueError("split_interval must be greater than 1.")

	input_path = Path(args.input_jsonl).resolve()
	train_path = Path(args.train_jsonl).resolve()
	eval_path = Path(args.eval_jsonl).resolve()
	manifest_path = Path(args.manifest_json).resolve()

	train_path.parent.mkdir(parents=True, exist_ok=True)
	eval_path.parent.mkdir(parents=True, exist_ok=True)

	total_records = 0
	train_records = 0
	eval_records = 0

	with input_path.open("r", encoding="utf-8") as input_handle, train_path.open("w", encoding="utf-8") as train_handle, eval_path.open("w", encoding="utf-8") as eval_handle:
		for normalized_index, line in enumerate(input_handle):
			if not line.strip():
				continue
			total_records += 1
			if normalized_index % args.split_interval == 0:
				eval_handle.write(line)
				eval_records += 1
			else:
				train_handle.write(line)
				train_records += 1

	manifest = {
		"input_jsonl": str(input_path),
		"train_jsonl": str(train_path),
		"eval_jsonl": str(eval_path),
		"split_mode": "interval",
		"split_interval": args.split_interval,
		"total_records": total_records,
		"train_records": train_records,
		"eval_records": eval_records,
		"eval_rule": f"record_index % {args.split_interval} == 0",
	}
	write_json(manifest_path, manifest)
	print(
		f"=== matched trajectory split written: train={train_path}, eval={eval_path}, "
		f"train_records={train_records}, eval_records={eval_records}, manifest={manifest_path} ==="
	)


if __name__ == "__main__":
	main()