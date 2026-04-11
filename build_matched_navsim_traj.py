import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from qwen_VQA.navsim_data import iter_records, normalize_image_field, normalize_obs_path, write_json


DEFAULT_RECOGDRIVE_JSONL = "/home/ma-user/work/data/dataset_navsim_recogdrive_updated.jsonl"
DEFAULT_TRAJ_JSON = "/home/ma-user/work/data/navsim_1view_4s_onlytraj_668k.json"
DEFAULT_OUTPUT_JSONL = "/home/ma-user/work/data/navsim_traj_85k.jsonl"
DEFAULT_MANIFEST_JSON = "/home/ma-user/work/data/navsim_traj_85k.manifest.json"


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Build a trajectory subset aligned to the unique front-view images in RecogDrive."
	)
	parser.add_argument("--recogdrive-jsonl", default=DEFAULT_RECOGDRIVE_JSONL)
	parser.add_argument("--traj-json", default=DEFAULT_TRAJ_JSON)
	parser.add_argument("--output-jsonl", default=DEFAULT_OUTPUT_JSONL)
	parser.add_argument("--manifest-json", default=DEFAULT_MANIFEST_JSON)
	return parser.parse_args()


def extract_primary_image_key(record: Dict[str, Any]) -> str:
	image = record.get("image")
	if isinstance(image, list):
		image = image[0] if image else ""
	if not image:
		return ""
	return normalize_obs_path(str(image))


def iter_recogdrive_records(path: Path) -> Iterator[Dict[str, Any]]:
	with path.open("r", encoding="utf-8") as handle:
		for line in handle:
			if not line.strip():
				continue
			yield json.loads(line)


def collect_recogdrive_image_order(path: Path) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
	ordered_keys: List[str] = []
	metadata_by_key: Dict[str, Dict[str, Any]] = {}
	for record in iter_recogdrive_records(path):
		image_key = extract_primary_image_key(record)
		if not image_key:
			continue
		row_id = str(record.get("id", ""))
		if image_key not in metadata_by_key:
			ordered_keys.append(image_key)
			metadata_by_key[image_key] = {
				"first_recogdrive_id": row_id,
				"recogdrive_row_count": 1,
			}
			continue
		metadata_by_key[image_key]["recogdrive_row_count"] += 1
	return ordered_keys, metadata_by_key


def collect_matching_traj_records(path: Path, target_keys: set[str]) -> Dict[str, Dict[str, Any]]:
	matched: Dict[str, Dict[str, Any]] = {}
	for record in iter_records(path):
		image_key = extract_primary_image_key(record)
		if not image_key or image_key not in target_keys:
			continue
		if image_key in matched:
			raise ValueError(f"Duplicate trajectory image key encountered: {image_key}")
		normalized_record = dict(record)
		normalize_image_field(normalized_record)
		matched[image_key] = normalized_record
	return matched


def write_matched_jsonl(
	output_path: Path,
	ordered_keys: List[str],
	matched_records: Dict[str, Dict[str, Any]],
) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as handle:
		for image_key in ordered_keys:
			record = matched_records.get(image_key)
			if record is None:
				raise KeyError(f"Missing matched trajectory record for {image_key}")
			handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
	args = parse_args()
	recogdrive_path = Path(args.recogdrive_jsonl).resolve()
	traj_path = Path(args.traj_json).resolve()
	output_path = Path(args.output_jsonl).resolve()
	manifest_path = Path(args.manifest_json).resolve()

	ordered_keys, metadata_by_key = collect_recogdrive_image_order(recogdrive_path)
	target_keys = set(ordered_keys)
	matched_records = collect_matching_traj_records(traj_path, target_keys)

	missing_keys = [image_key for image_key in ordered_keys if image_key not in matched_records]
	if missing_keys:
		raise RuntimeError(
			f"Found {len(missing_keys)} RecogDrive images without a trajectory match. "
			f"First missing key: {missing_keys[0]}"
		)

	write_matched_jsonl(output_path, ordered_keys, matched_records)

	occurrence_values = [metadata["recogdrive_row_count"] for metadata in metadata_by_key.values()]
	manifest = {
		"recogdrive_jsonl": str(recogdrive_path),
		"traj_json": str(traj_path),
		"output_jsonl": str(output_path),
		"match_key": "normalized_primary_image_path",
		"ordering": "first_unique_image_occurrence_in_recogdrive",
		"recogdrive_unique_images": len(ordered_keys),
		"matched_traj_records": len(matched_records),
		"missing_matches": 0,
		"recogdrive_row_count_per_image": {
			"min": min(occurrence_values) if occurrence_values else 0,
			"max": max(occurrence_values) if occurrence_values else 0,
			"avg": round(sum(occurrence_values) / len(occurrence_values), 3) if occurrence_values else 0.0,
		},
		"first_examples": [
			{
				"image": image_key,
				"traj_id": matched_records[image_key].get("id"),
				"recogdrive_first_id": metadata_by_key[image_key]["first_recogdrive_id"],
				"recogdrive_row_count": metadata_by_key[image_key]["recogdrive_row_count"],
			}
			for image_key in ordered_keys[:10]
		],
	}
	write_json(manifest_path, manifest)
	print(
		f"=== matched trajectory subset written: output={output_path}, records={len(matched_records)}, "
		f"manifest={manifest_path} ==="
	)


if __name__ == "__main__":
	main()