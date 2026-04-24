import math
import re
import string
from typing import Dict, List, Optional, Sequence, Tuple


PLANNING_OUTPUT_PATTERN = re.compile(
	r"coc\s*:\s*(?P<coc>.*?)\s*trajectory\s*:\s*(?P<traj>.*)",
	re.IGNORECASE | re.DOTALL,
)
STRUCTURED_TRAJECTORY_BODY_PATTERN = (
	r"\[\s*(?:\(\s*[-+0-9eE.]+\s*,\s*[-+0-9eE.]+\s*\)\s*"
	r"(?:,\s*\(\s*[-+0-9eE.]+\s*,\s*[-+0-9eE.]+\s*\)\s*)*)?\]"
)
STRICT_PLANNING_OUTPUT_PATTERN = re.compile(
	rf"^\s*coc\s*:\s*(?P<coc>[^\n]+?)\s*[\r\n]+\s*trajectory\s*:\s*(?P<traj>{STRUCTURED_TRAJECTORY_BODY_PATTERN})\s*$",
	re.IGNORECASE,
)
FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def normalize_text(text: str) -> str:
	text = text.strip().lower()
	text = text.replace("\n", " ")
	text = text.translate(str.maketrans("", "", string.punctuation))
	text = re.sub(r"\s+", " ", text)
	return text.strip()


def parse_trajectory_points(traj_text: str) -> Optional[List[Tuple[float, float]]]:
	if not isinstance(traj_text, str):
		return None

	raw_numbers = FLOAT_PATTERN.findall(traj_text)
	if len(raw_numbers) < 2 or len(raw_numbers) % 2 != 0:
		return None

	try:
		numbers = [float(value) for value in raw_numbers]
	except ValueError:
		return None

	return [(numbers[index], numbers[index + 1]) for index in range(0, len(numbers), 2)]


def parse_planning_output(text: str) -> Dict[str, object]:
	if not isinstance(text, str):
		return {"is_valid": False, "coc": "", "trajectory": [], "raw": text}

	strict_match = STRICT_PLANNING_OUTPUT_PATTERN.match(text.strip())
	if strict_match is not None:
		coc_text = strict_match.group("coc").strip()
		trajectory_points = parse_trajectory_points(strict_match.group("traj").strip())
		is_valid = bool(coc_text) and trajectory_points is not None
		return {
			"is_valid": is_valid,
			"coc": coc_text,
			"trajectory": trajectory_points or [],
			"raw": text,
		}

	relaxed_match = PLANNING_OUTPUT_PATTERN.search(text.strip())
	if relaxed_match is None:
		return {"is_valid": False, "coc": "", "trajectory": [], "raw": text}

	coc_text = relaxed_match.group("coc").strip()
	trajectory_points = parse_trajectory_points(relaxed_match.group("traj").strip())
	return {
		"is_valid": False,
		"coc": coc_text,
		"trajectory": trajectory_points or [],
		"raw": text,
	}


def infer_action_label(coc_text: str) -> str:
	norm = normalize_text(coc_text)
	action_rules = [
		("stop", ["stop", "red traffic light", "stop sign"]),
		("yield", ["yield", "pedestrian", "crosswalk"]),
		("keep_distance", ["keep distance", "following gap", "lead vehicle"]),
		("keep_lane", ["keep lane", "lane ahead is clear"]),
		("accelerate", ["accelerate", "turns green", "proceed through the intersection"]),
		("slow_down", ["slow down", "adapt speed", "curve ahead", "road curvature"]),
	]
	for label, keywords in action_rules:
		if any(keyword in norm for keyword in keywords):
			return label
	return "other"


def average_displacement_error(
	pred_points: Sequence[Tuple[float, float]],
	target_points: Sequence[Tuple[float, float]],
) -> Optional[float]:
	if not pred_points or not target_points:
		return None
	point_count = min(len(pred_points), len(target_points))
	if point_count == 0:
		return None

	distance_sum = 0.0
	for index in range(point_count):
		pred_x, pred_y = pred_points[index]
		target_x, target_y = target_points[index]
		distance_sum += math.hypot(pred_x - target_x, pred_y - target_y)
	return distance_sum / point_count


def final_displacement_error(
	pred_points: Sequence[Tuple[float, float]],
	target_points: Sequence[Tuple[float, float]],
) -> Optional[float]:
	if not pred_points or not target_points:
		return None
	pred_x, pred_y = pred_points[min(len(pred_points), len(target_points)) - 1]
	target_x, target_y = target_points[min(len(pred_points), len(target_points)) - 1]
	return math.hypot(pred_x - target_x, pred_y - target_y)


def evaluate_prediction_pairs(
	predictions: Sequence[str],
	references: Sequence[str],
	expected_waypoint_count: Optional[int] = None,
) -> Dict[str, float]:
	if len(predictions) != len(references):
		raise ValueError("predictions and references must have the same length")

	total_count = len(predictions)
	if total_count == 0:
		return {
			"sample_count": 0,
			"valid_format_rate": 0.0,
			"coc_exact_match_rate": 0.0,
			"action_accuracy": 0.0,
			"waypoint_count_accuracy": 0.0,
			"trajectory_ade": 0.0,
			"trajectory_fde": 0.0,
		}

	valid_count = 0
	coc_match_count = 0
	action_match_count = 0
	waypoint_match_count = 0
	ade_values: List[float] = []
	fde_values: List[float] = []

	for pred_text, ref_text in zip(predictions, references):
		pred = parse_planning_output(pred_text)
		ref = parse_planning_output(ref_text)

		if pred["is_valid"]:
			valid_count += 1

		pred_coc = normalize_text(str(pred["coc"]))
		ref_coc = normalize_text(str(ref["coc"]))
		if pred_coc and pred_coc == ref_coc:
			coc_match_count += 1

		if infer_action_label(str(pred["coc"])) == infer_action_label(str(ref["coc"])):
			action_match_count += 1

		pred_traj = pred["trajectory"]
		ref_traj = ref["trajectory"]
		if expected_waypoint_count is None:
			expected_count = len(ref_traj)
		else:
			expected_count = expected_waypoint_count

		if len(pred_traj) == expected_count:
			waypoint_match_count += 1

		ade = average_displacement_error(pred_traj, ref_traj)
		fde = final_displacement_error(pred_traj, ref_traj)
		if ade is not None:
			ade_values.append(ade)
		if fde is not None:
			fde_values.append(fde)

	return {
		"sample_count": float(total_count),
		"valid_format_rate": valid_count / total_count,
		"coc_exact_match_rate": coc_match_count / total_count,
		"action_accuracy": action_match_count / total_count,
		"waypoint_count_accuracy": waypoint_match_count / total_count,
		"trajectory_ade": sum(ade_values) / len(ade_values) if ade_values else 0.0,
		"trajectory_fde": sum(fde_values) / len(fde_values) if fde_values else 0.0,
	}


def format_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
	formatted: Dict[str, float] = {}
	for key, value in metrics.items():
		if isinstance(value, float):
			formatted[key] = round(value, 6)
		else:
			formatted[key] = value
	return formatted
