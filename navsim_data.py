import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

OBS_IMAGE_PREFIX = "obs://yw-2030-extern/Partner_Zhu/navsim/navsim-data/sensor_blobs/trainval"
PLANNING_OUTPUT_PATTERN = re.compile(
    r"coc\s*:\s*(?P<coc>.*?)\s*trajectory\s*:\s*(?P<traj>.*)",
    re.IGNORECASE | re.DOTALL,
)
TRAJECTORY_LINE_PATTERN = re.compile(r"trajectory\s*:\s*([^\n]+)", re.IGNORECASE)
WAYPOINT_PROMPT_PATTERN = re.compile(r"\b\d+\s+new\s+waypoints\b", re.IGNORECASE)
FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
TRAJECTORY_OUTPUT_PREFIX = "trajectory:"
TRAJECTORY_PROMPT_MARKER = "Respond with exactly one line."
COC_PROMPT_MARKER = "Respond with exactly two lines."
PREPARE_PROGRESS_INTERVAL = 10000


def log_prepare_progress(label: str, **metrics: Any) -> None:
    metric_text = ", ".join(f"{key}={value}" for key, value in metrics.items())
    if metric_text:
        print(f"=== {label}: {metric_text} ===")
    else:
        print(f"=== {label} ===")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_jsonl_records(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)


def iter_json_array_records(path: Path, chunk_size: int = 1 << 20) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    with path.open("r", encoding="utf-8") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            buffer += chunk
            if not started:
                stripped = buffer.lstrip()
                if not stripped:
                    buffer = ""
                    continue
                if stripped[0] != "[":
                    raise ValueError(f"Expected a JSON array in {path}")
                started = True
                buffer = stripped[1:]

            while True:
                buffer = buffer.lstrip()
                if not buffer:
                    break
                if buffer[0] == "]":
                    return
                if buffer[0] == ",":
                    buffer = buffer[1:]
                    continue
                try:
                    record, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    break
                yield record
                buffer = buffer[end:]

    buffer = buffer.lstrip()
    while buffer:
        if buffer[0] == "]":
            return
        if buffer[0] == ",":
            buffer = buffer[1:].lstrip()
            continue
        record, end = decoder.raw_decode(buffer)
        yield record
        buffer = buffer[end:].lstrip()


def iter_records(path: Path) -> Iterator[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        yield from iter_jsonl_records(path)
        return
    if path.suffix.lower() == ".json":
        yield from iter_json_array_records(path)
        return
    raise ValueError(f"Unsupported dataset format: {path}")


def normalize_obs_path(path: str) -> str:
    if not isinstance(path, str):
        return path

    normalized = path.strip().replace("\\", "/")
    known_prefixes = [
        OBS_IMAGE_PREFIX,
        "obs://yw-2030-extern/Public/Datasetsnavsim_dataset/sensor_blobs/trainval",
        "./NAVSIM/dataset/sensor_blobs/trainval",
        "NAVSIM/dataset/sensor_blobs/trainval",
    ]
    for prefix in known_prefixes:
        if normalized.startswith(prefix):
            suffix = normalized[len(prefix):].lstrip("/")
            return f"{OBS_IMAGE_PREFIX}/{suffix}"

    marker = "/sensor_blobs/trainval/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1].lstrip("/")
        return f"{OBS_IMAGE_PREFIX}/{suffix}"
    return normalized


def normalize_image_field(record: Dict[str, Any]) -> None:
    images = record.get("image") or []
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, list):
        images = []
    record["image"] = [normalize_obs_path(str(image_path)) for image_path in images if image_path]


def ensure_image_token(prompt: str) -> str:
    prompt = str(prompt or "").strip()
    if "<image>" in prompt:
        return prompt
    if not prompt:
        return "<image>"
    return f"<image>\n{prompt}"


def normalize_prompt_waypoint_count(prompt: str, waypoint_count: int) -> str:
    prompt = ensure_image_token(prompt)
    if WAYPOINT_PROMPT_PATTERN.search(prompt):
        return WAYPOINT_PROMPT_PATTERN.sub(f"{waypoint_count} new waypoints", prompt, count=1)
    return prompt


def append_instruction_block(prompt: str, lines: List[str], marker: str) -> str:
    normalized_prompt = str(prompt or "").rstrip()
    if marker.lower() in normalized_prompt.lower():
        return normalized_prompt

    instruction_block = "\n".join(lines)
    if not normalized_prompt:
        return instruction_block
    return f"{normalized_prompt}\n{instruction_block}"


def ensure_traj_output_instruction(prompt: str, waypoint_count: int) -> str:
    return append_instruction_block(
        prompt,
        [
            TRAJECTORY_PROMPT_MARKER,
            "Start the line with trajectory:[ and end it with ].",
            f"Write exactly {waypoint_count} waypoint pairs inside the brackets.",
            "Each pair must use signed decimals with exactly 2 decimal places, with no zero-padding before the integer part (for example: (+7.35,-0.15), (+0.00, +12.40)).",
            "Do not output any extra words.",
        ],
        TRAJECTORY_PROMPT_MARKER,
    )


def ensure_coc_output_instruction(prompt: str, waypoint_count: int) -> str:
    return append_instruction_block(
        prompt,
        [
            COC_PROMPT_MARKER,
            "Line 1 must be coc:<one short sentence>.",
            "Line 2 must start with trajectory:[ and end with ].",
            f"Write exactly {waypoint_count} waypoint pairs on line 2.",
            "Each pair must use signed decimals with exactly 2 decimal places, with no zero-padding before the integer part (for example: (+7.35,-0.15), (+0.00, +12.40)).",
            "Do not output any extra words.",
        ],
        COC_PROMPT_MARKER,
    )


def normalize_coc_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "").strip())
    if normalized and normalized[-1] not in ".!?":
        normalized += "."
    return normalized


def extract_trajectory_points(text: str) -> List[Tuple[float, float]]:
    if not isinstance(text, str):
        return []

    candidate = text.strip()
    match = PLANNING_OUTPUT_PATTERN.search(candidate)
    if match is not None:
        candidate = match.group("traj").strip()
    else:
        line_match = TRAJECTORY_LINE_PATTERN.search(candidate)
        if line_match is not None:
            candidate = line_match.group(1).strip()

    candidate = candidate.replace("[PT,", " ").replace("[PT", " ")
    numbers = FLOAT_PATTERN.findall(candidate)
    if len(numbers) < 2 or len(numbers) % 2 != 0:
        return []

    values = [float(number) for number in numbers]
    return [(values[index], values[index + 1]) for index in range(0, len(values), 2)]


def format_float(value: float) -> str:
    rounded = 0.0 if abs(float(value)) < 0.005 else float(value)
    return f"{rounded:+.2f}"


def format_trajectory_points(points: List[Tuple[float, float]]) -> str:
    tokens: List[str] = []
    for x_value, y_value in points:
        tokens.append(f"({format_float(x_value)},{format_float(y_value)})")
    return f"[{','.join(tokens)}]"


def iter_single_turn_records(record: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    conversations = record.get("conversations") or []
    if not isinstance(conversations, list):
        return

    if len(conversations) == 2 and conversations[0].get("from") == "human" and conversations[1].get("from") == "gpt":
        yield copy.deepcopy(record)
        return

    base_id = str(record.get("id", "sample"))
    pair_index = 0
    index = 0
    while index + 1 < len(conversations):
        human_turn = conversations[index]
        assistant_turn = conversations[index + 1]
        if human_turn.get("from") == "human" and assistant_turn.get("from") == "gpt":
            single_turn_record = copy.deepcopy(record)
            single_turn_record["id"] = f"{base_id}_{pair_index}"
            single_turn_record["source_turn_index"] = index
            single_turn_record["conversations"] = [copy.deepcopy(human_turn), copy.deepcopy(assistant_turn)]
            yield single_turn_record
            pair_index += 1
            index += 2
            continue
        index += 1


def normalize_vqa_record(record: Dict[str, Any], waypoint_count: int) -> List[Dict[str, Any]]:
    output_rows: List[Dict[str, Any]] = []
    for row in iter_single_turn_records(record):
        normalize_image_field(row)
        if not row.get("image"):
            continue
        human_turn, assistant_turn = row["conversations"]
        human_turn["value"] = ensure_image_token(human_turn.get("value", ""))
        assistant_turn["value"] = str(assistant_turn.get("value", "")).strip()
        if not assistant_turn["value"]:
            continue
        output_rows.append(row)
    return output_rows


def normalize_coc_record(record: Dict[str, Any], waypoint_count: int) -> List[Dict[str, Any]]:
    rows = list(iter_single_turn_records(record))
    if not rows:
        return []

    row = rows[0]
    normalize_image_field(row)
    if not row.get("image"):
        return []

    human_turn, assistant_turn = row["conversations"]
    human_turn["value"] = ensure_coc_output_instruction(
        normalize_prompt_waypoint_count(human_turn.get("value", ""), waypoint_count),
        waypoint_count,
    )

    match = PLANNING_OUTPUT_PATTERN.search(str(assistant_turn.get("value", "")).strip())
    if match is None:
        return []

    coc_text = normalize_coc_text(match.group("coc"))
    points = extract_trajectory_points(match.group("traj"))[:waypoint_count]
    if len(points) != waypoint_count:
        return []

    assistant_turn["value"] = f"coc:{coc_text}\n{TRAJECTORY_OUTPUT_PREFIX}{format_trajectory_points(points)}"
    return [row]


def normalize_traj_record(record: Dict[str, Any], waypoint_count: int) -> List[Dict[str, Any]]:
    rows = list(iter_single_turn_records(record))
    if not rows:
        return []

    row = rows[0]
    normalize_image_field(row)
    if not row.get("image"):
        return []

    human_turn, assistant_turn = row["conversations"]
    human_turn["value"] = ensure_traj_output_instruction(
        normalize_prompt_waypoint_count(human_turn.get("value", ""), waypoint_count),
        waypoint_count,
    )

    points = extract_trajectory_points(str(assistant_turn.get("value", "")))[:waypoint_count]
    if len(points) != waypoint_count:
        return []
    assistant_turn["value"] = f"{TRAJECTORY_OUTPUT_PREFIX}{format_trajectory_points(points)}"
    return [row]


def get_normalizer(task_name: str):
    normalized_task = str(task_name or "").strip().lower()
    if normalized_task == "vqa":
        return normalize_vqa_record
    if normalized_task == "coc":
        return normalize_coc_record
    if normalized_task in {"traj", "trajectory"}:
        return normalize_traj_record
    raise ValueError(f"Unsupported task name: {task_name}")


def _empty_stats(source_path: Path, task_name: str, split_mode: str) -> Dict[str, Any]:
    return {
        "task_name": task_name,
        "source_path": str(source_path),
        "split_mode": split_mode,
        "input_records": 0,
        "normalized_records": 0,
        "dropped_records": 0,
        "reason_counter": {},
    }


def normalize_records_to_jsonl(
    source_path: Path,
    output_path: Path,
    task_name: str,
    waypoint_count: int,
) -> Dict[str, Any]:
    normalizer = get_normalizer(task_name)
    stats = _empty_stats(source_path, task_name, "explicit")
    reason_counter: Counter[str] = Counter()

    log_prepare_progress(
        "开始规范化 JSONL",
        task=task_name,
        source=source_path,
        target=output_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_handle:
        for raw_record in iter_records(source_path):
            stats["input_records"] += 1
            try:
                normalized_rows = normalizer(raw_record, waypoint_count)
            except Exception as exc:
                reason_counter[f"exception:{type(exc).__name__}"] += 1
                continue
            if not normalized_rows:
                reason_counter["dropped_or_empty"] += 1
                continue
            for row in normalized_rows:
                output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["normalized_records"] += 1
            if stats["input_records"] % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "JSONL 规范化进度",
                    task=task_name,
                    input_records=stats["input_records"],
                    normalized_records=stats["normalized_records"],
                    target=output_path.name,
                )

    stats["dropped_records"] = stats["input_records"] - stats["normalized_records"]
    stats["reason_counter"] = dict(reason_counter)
    log_prepare_progress(
        "JSONL 规范化完成",
        task=task_name,
        input_records=stats["input_records"],
        normalized_records=stats["normalized_records"],
        target=output_path,
    )
    return stats


def prepare_supervised_splits(
    source_path: Path,
    task_name: str,
    train_output_path: Path,
    eval_output_path: Path,
    manifest_path: Path,
    waypoint_count: int,
    split_mode: str,
    split_interval: int,
    eval_ratio: float,
    seed: int,
    train_source_path: Optional[Path] = None,
    eval_source_path: Optional[Path] = None,
) -> Dict[str, Any]:
    normalizer = get_normalizer(task_name)

    log_prepare_progress(
        "开始生成监督数据划分",
        task=task_name,
        source=source_path,
        split_mode=split_mode,
    )

    if train_source_path and eval_source_path:
        train_stats = normalize_records_to_jsonl(train_source_path, train_output_path, task_name, waypoint_count)
        eval_stats = normalize_records_to_jsonl(eval_source_path, eval_output_path, task_name, waypoint_count)
        manifest = {
            "task_name": task_name,
            "split_mode": "explicit",
            "seed": seed,
            "waypoint_count": waypoint_count,
            "train_source_path": str(train_source_path),
            "eval_source_path": str(eval_source_path),
            "train_records": train_stats["normalized_records"],
            "eval_records": eval_stats["normalized_records"],
            "train_stats": train_stats,
            "eval_stats": eval_stats,
        }
        write_json(manifest_path, manifest)
        return manifest

    normalized_split_mode = str(split_mode or "interval").strip().lower()
    if normalized_split_mode not in {"interval", "random"}:
        raise ValueError(f"Unsupported split mode: {split_mode}")

    if normalized_split_mode == "random":
        buffered_rows: List[Dict[str, Any]] = []
        reason_counter: Counter[str] = Counter()
        input_records = 0
        for raw_record in iter_records(source_path):
            input_records += 1
            try:
                normalized_rows = normalizer(raw_record, waypoint_count)
            except Exception as exc:
                reason_counter[f"exception:{type(exc).__name__}"] += 1
                continue
            if not normalized_rows:
                reason_counter["dropped_or_empty"] += 1
                continue
            buffered_rows.extend(normalized_rows)
            if input_records % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "监督划分进度",
                    task=task_name,
                    split_mode=normalized_split_mode,
                    input_records=input_records,
                    normalized_records=len(buffered_rows),
                )

        if len(buffered_rows) < 2:
            raise ValueError("At least 2 normalized records are required to create train/eval splits.")

        import random

        random.Random(seed).shuffle(buffered_rows)
        eval_count = max(1, min(int(len(buffered_rows) * eval_ratio), len(buffered_rows) - 1))
        eval_rows = buffered_rows[:eval_count]
        train_rows = buffered_rows[eval_count:]
        write_jsonl(train_output_path, train_rows)
        write_jsonl(eval_output_path, eval_rows)
        manifest = {
            "task_name": task_name,
            "source_path": str(source_path),
            "split_mode": normalized_split_mode,
            "seed": seed,
            "waypoint_count": waypoint_count,
            "input_records": input_records,
            "normalized_records": len(buffered_rows),
            "dropped_records": input_records - len(buffered_rows),
            "reason_counter": dict(reason_counter),
            "train_records": len(train_rows),
            "eval_records": len(eval_rows),
            "eval_ratio": eval_ratio,
        }
        write_json(manifest_path, manifest)
        return manifest

    if split_interval <= 1:
        raise ValueError("split_interval must be greater than 1 for interval-based splits.")

    input_records = 0
    normalized_records = 0
    train_records = 0
    eval_records = 0
    reason_counter: Counter[str] = Counter()
    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_output_path.parent.mkdir(parents=True, exist_ok=True)

    with train_output_path.open("w", encoding="utf-8") as train_handle, eval_output_path.open("w", encoding="utf-8") as eval_handle:
        for raw_record in iter_records(source_path):
            input_records += 1
            try:
                normalized_rows = normalizer(raw_record, waypoint_count)
            except Exception as exc:
                reason_counter[f"exception:{type(exc).__name__}"] += 1
                continue
            if not normalized_rows:
                reason_counter["dropped_or_empty"] += 1
                continue

            for row in normalized_rows:
                destination_handle = eval_handle if normalized_records % split_interval == 0 else train_handle
                destination_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                if destination_handle is eval_handle:
                    eval_records += 1
                else:
                    train_records += 1
                normalized_records += 1
            if input_records % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "监督划分进度",
                    task=task_name,
                    split_mode=normalized_split_mode,
                    input_records=input_records,
                    normalized_records=normalized_records,
                    train_records=train_records,
                    eval_records=eval_records,
                )

    manifest = {
        "task_name": task_name,
        "source_path": str(source_path),
        "split_mode": normalized_split_mode,
        "seed": seed,
        "waypoint_count": waypoint_count,
        "split_interval": split_interval,
        "input_records": input_records,
        "normalized_records": normalized_records,
        "dropped_records": input_records - normalized_records,
        "reason_counter": dict(reason_counter),
        "train_records": train_records,
        "eval_records": eval_records,
    }
    write_json(manifest_path, manifest)
    log_prepare_progress(
        "监督数据划分完成",
        task=task_name,
        train_records=train_records,
        eval_records=eval_records,
        manifest=manifest_path,
    )
    return manifest


def prepare_trajectory_eval_split(
    source_path: Path,
    output_path: Path,
    manifest_path: Path,
    waypoint_count: int,
    split_interval: int,
    max_samples: int = 0,
) -> Dict[str, Any]:
    if split_interval <= 1:
        raise ValueError("split_interval must be greater than 1 for trajectory eval preparation.")

    normalizer = get_normalizer("traj")
    input_records = 0
    normalized_records = 0
    selected_records = 0
    reason_counter: Counter[str] = Counter()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_prepare_progress(
        "开始准备 trajectory eval",
        source=source_path,
        target=output_path,
        split_interval=split_interval,
        max_samples=max_samples if max_samples > 0 else "all",
    )
    with output_path.open("w", encoding="utf-8") as output_handle:
        for raw_record in iter_records(source_path):
            input_records += 1
            try:
                normalized_rows = normalizer(raw_record, waypoint_count)
            except Exception as exc:
                reason_counter[f"exception:{type(exc).__name__}"] += 1
                continue
            if not normalized_rows:
                reason_counter["dropped_or_empty"] += 1
                continue

            for row in normalized_rows:
                if normalized_records % split_interval == 0:
                    output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    selected_records += 1
                    if max_samples > 0 and selected_records >= max_samples:
                        manifest = {
                            "task_name": "trajectory_eval",
                            "source_path": str(source_path),
                            "output_path": str(output_path),
                            "waypoint_count": waypoint_count,
                            "split_interval": split_interval,
                            "input_records": input_records,
                            "normalized_records_seen": normalized_records + 1,
                            "selected_records": selected_records,
                            "reason_counter": dict(reason_counter),
                        }
                        write_json(manifest_path, manifest)
                        return manifest
                normalized_records += 1
            if input_records % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "trajectory eval 准备进度",
                    input_records=input_records,
                    normalized_records_seen=normalized_records,
                    selected_records=selected_records,
                )

    manifest = {
        "task_name": "trajectory_eval",
        "source_path": str(source_path),
        "output_path": str(output_path),
        "waypoint_count": waypoint_count,
        "split_interval": split_interval,
        "input_records": input_records,
        "normalized_records_seen": normalized_records,
        "selected_records": selected_records,
        "reason_counter": dict(reason_counter),
    }
    write_json(manifest_path, manifest)
    log_prepare_progress(
        "trajectory eval 准备完成",
        output=output_path,
        selected_records=selected_records,
        manifest=manifest_path,
    )
    return manifest


def parse_mixing_ratio(mixing_ratio: str) -> Tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", str(mixing_ratio or ""))
    if match is None:
        raise ValueError(f"Invalid mixing_ratio format: {mixing_ratio!r}. Expected '<vqa>:<traj>'.")

    vqa_ratio = int(match.group(1))
    traj_ratio = int(match.group(2))
    if vqa_ratio <= 0:
        raise ValueError(f"mixing_ratio VQA part must be > 0: {mixing_ratio!r}")
    if traj_ratio < 0:
        raise ValueError(f"mixing_ratio Traj part must be >= 0: {mixing_ratio!r}")
    return vqa_ratio, traj_ratio


def count_jsonl_records(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def build_evenly_spaced_indices(total_records: int, selected_records: int) -> List[int]:
    if selected_records < 0:
        raise ValueError(f"selected_records must be >= 0, got {selected_records}")
    if selected_records > total_records:
        raise ValueError(
            f"selected_records must be <= total_records, got {selected_records} > {total_records}"
        )
    if selected_records == 0:
        return []
    return [(index * total_records) // selected_records for index in range(selected_records)]


def write_evenly_sampled_jsonl(
    source_path: Path,
    output_path: Path,
    total_records: int,
    selected_records: int,
) -> int:
    selected_indices = build_evenly_spaced_indices(total_records, selected_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log_prepare_progress(
        "开始均匀抽样 JSONL",
        source=source_path,
        target=output_path,
        total_records=total_records,
        selected_records=selected_records,
    )

    next_selection_index = 0
    current_index = 0
    written_records = 0
    with source_path.open("r", encoding="utf-8") as input_handle, output_path.open("w", encoding="utf-8") as output_handle:
        for line in input_handle:
            if not line.strip():
                continue
            if next_selection_index < len(selected_indices) and current_index == selected_indices[next_selection_index]:
                output_handle.write(line)
                written_records += 1
                next_selection_index += 1
                if next_selection_index >= len(selected_indices):
                    break
            current_index += 1
            if current_index > 0 and current_index % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "均匀抽样进度",
                    source=source_path.name,
                    scanned_records=current_index,
                    written_records=written_records,
                )

    if written_records != selected_records:
        raise ValueError(
            f"Failed to sample the expected number of VQA rows: expected={selected_records}, written={written_records}"
        )
    log_prepare_progress(
        "均匀抽样完成",
        target=output_path,
        written_records=written_records,
    )
    return written_records


def scan_available_trajectory_train_rows(
    traj_source_path: Path,
    waypoint_count: int,
    split_interval: int,
    exclude_interval_holdout: bool,
) -> Dict[str, Any]:
    normalizer = get_normalizer("traj")
    input_records_scanned = 0
    traj_normalized_seen = 0
    traj_eval_holdout_skipped = 0
    available_traj_records = 0
    reason_counter: Counter[str] = Counter()

    log_prepare_progress(
        "开始扫描可用轨迹训练行",
        source=traj_source_path,
        split_interval=split_interval,
        exclude_interval_holdout=exclude_interval_holdout,
    )

    for raw_record in iter_records(traj_source_path):
        input_records_scanned += 1
        try:
            normalized_rows = normalizer(raw_record, waypoint_count)
        except Exception as exc:
            reason_counter[f"exception:{type(exc).__name__}"] += 1
            continue
        if not normalized_rows:
            reason_counter["dropped_or_empty"] += 1
            continue

        for _row in normalized_rows:
            is_eval_holdout = exclude_interval_holdout and traj_normalized_seen % split_interval == 0
            traj_normalized_seen += 1
            if is_eval_holdout:
                traj_eval_holdout_skipped += 1
                continue
            available_traj_records += 1
        if input_records_scanned % PREPARE_PROGRESS_INTERVAL == 0:
            log_prepare_progress(
                "轨迹训练行扫描进度",
                source=traj_source_path.name,
                input_records_scanned=input_records_scanned,
                available_traj_records=available_traj_records,
                traj_eval_holdout_skipped=traj_eval_holdout_skipped,
            )

    stats = {
        "traj_input_records_scanned": input_records_scanned,
        "traj_normalized_records_seen": traj_normalized_seen,
        "traj_eval_holdout_skipped": traj_eval_holdout_skipped,
        "available_traj_records": available_traj_records,
        "reason_counter": dict(reason_counter),
    }
    log_prepare_progress(
        "轨迹训练行扫描完成",
        source=traj_source_path,
        available_traj_records=available_traj_records,
        traj_eval_holdout_skipped=traj_eval_holdout_skipped,
    )
    return stats


def write_sampled_trajectory_rows(
    traj_source_path: Path,
    output_path: Path,
    waypoint_count: int,
    split_interval: int,
    exclude_interval_holdout: bool,
    available_traj_records: int,
    selected_records: int,
) -> int:
    normalizer = get_normalizer("traj")
    selected_indices = build_evenly_spaced_indices(available_traj_records, selected_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log_prepare_progress(
        "开始抽样轨迹训练行",
        source=traj_source_path,
        target=output_path,
        available_traj_records=available_traj_records,
        selected_records=selected_records,
    )

    next_selection_index = 0
    available_index = 0
    traj_normalized_seen = 0
    selected_traj_records = 0
    with output_path.open("w", encoding="utf-8") as traj_handle:
        for raw_record in iter_records(traj_source_path):
            try:
                normalized_rows = normalizer(raw_record, waypoint_count)
            except Exception:
                continue
            if not normalized_rows:
                continue

            for row in normalized_rows:
                is_eval_holdout = exclude_interval_holdout and traj_normalized_seen % split_interval == 0
                traj_normalized_seen += 1
                if is_eval_holdout:
                    continue

                if next_selection_index >= len(selected_indices):
                    break
                if available_index == selected_indices[next_selection_index]:
                    row = copy.deepcopy(row)
                    original_id = str(row.get("id") or f"traj_{selected_traj_records}")
                    row["id"] = f"trajmix_{selected_traj_records}_{original_id}"
                    traj_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    selected_traj_records += 1
                    next_selection_index += 1
                available_index += 1

            if next_selection_index >= len(selected_indices):
                break
            if traj_normalized_seen > 0 and traj_normalized_seen % PREPARE_PROGRESS_INTERVAL == 0:
                log_prepare_progress(
                    "轨迹训练行抽样进度",
                    source=traj_source_path.name,
                    normalized_seen=traj_normalized_seen,
                    selected_traj_records=selected_traj_records,
                )

    if selected_traj_records != selected_records:
        raise ValueError(
            "Failed to sample the expected number of trajectory rows: "
            f"expected={selected_records}, written={selected_traj_records}"
        )
    log_prepare_progress(
        "轨迹训练行抽样完成",
        target=output_path,
        selected_traj_records=selected_traj_records,
    )
    return selected_traj_records


def prepare_mixed_vqa_training_set(
    vqa_train_path: Path,
    vqa_component_output_path: Path,
    traj_source_path: Path,
    output_path: Path,
    traj_component_output_path: Path,
    manifest_path: Path,
    waypoint_count: int,
    split_interval: int,
    mixing_ratio: str,
    exclude_interval_holdout: bool = True,
) -> Dict[str, Any]:
    if exclude_interval_holdout and split_interval <= 1:
        raise ValueError("split_interval must be greater than 1 for mixed trajectory preparation.")

    vqa_ratio, traj_ratio = parse_mixing_ratio(mixing_ratio)
    vqa_train_records = count_jsonl_records(vqa_train_path)
    if traj_ratio == 0:
        max_complete_ratio_blocks = vqa_train_records // vqa_ratio if vqa_ratio > 0 else 0
        selected_vqa_records = vqa_train_records
        selected_traj_records = 0
        traj_scan_stats = {
            "traj_input_records_scanned": 0,
            "traj_normalized_records_seen": 0,
            "traj_eval_holdout_skipped": 0,
            "available_traj_records": 0,
            "reason_counter": {},
        }
        available_traj_records = 0
    else:
        traj_scan_stats = scan_available_trajectory_train_rows(
            traj_source_path=traj_source_path,
            waypoint_count=waypoint_count,
            split_interval=split_interval,
            exclude_interval_holdout=exclude_interval_holdout,
        )
        available_traj_records = int(traj_scan_stats["available_traj_records"])
        max_complete_ratio_blocks = min(
            vqa_train_records // vqa_ratio,
            available_traj_records // traj_ratio,
        )
        selected_vqa_records = max_complete_ratio_blocks * vqa_ratio
        selected_traj_records = max_complete_ratio_blocks * traj_ratio

    if traj_ratio > 0 and max_complete_ratio_blocks <= 0:
        raise ValueError(
            "Unable to satisfy the requested mixing_ratio with the available VQA and trajectory rows: "
            f"vqa_records={vqa_train_records}, available_traj_records={available_traj_records}, "
            f"mixing_ratio={mixing_ratio}"
        )

    selected_vqa_records = write_evenly_sampled_jsonl(
        source_path=vqa_train_path,
        output_path=vqa_component_output_path,
        total_records=vqa_train_records,
        selected_records=selected_vqa_records,
    )
    if traj_ratio == 0:
        traj_component_output_path.parent.mkdir(parents=True, exist_ok=True)
        traj_component_output_path.write_text("", encoding="utf-8")
    else:
        selected_traj_records = write_sampled_trajectory_rows(
            traj_source_path=traj_source_path,
            output_path=traj_component_output_path,
            waypoint_count=waypoint_count,
            split_interval=split_interval,
            exclude_interval_holdout=exclude_interval_holdout,
            available_traj_records=available_traj_records,
            selected_records=selected_traj_records,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mixed_train_records = 0
    with output_path.open("w", encoding="utf-8") as output_handle:
        for source_path in [vqa_component_output_path, traj_component_output_path]:
            with source_path.open("r", encoding="utf-8") as input_handle:
                for line in input_handle:
                    if not line.strip():
                        continue
                    output_handle.write(line)
                    mixed_train_records += 1

    manifest = {
        "task_name": "vqa_mix",
        "vqa_train_path": str(vqa_train_path),
        "vqa_component_output_path": str(vqa_component_output_path),
        "traj_source_path": str(traj_source_path),
        "mixed_output_path": str(output_path),
        "traj_component_output_path": str(traj_component_output_path),
        "mixing_ratio": mixing_ratio,
        "vqa_ratio": vqa_ratio,
        "traj_ratio": traj_ratio,
        "max_complete_ratio_blocks": max_complete_ratio_blocks,
        "vqa_train_records": vqa_train_records,
        "selected_vqa_records": selected_vqa_records,
        "available_traj_records": available_traj_records,
        "selected_traj_records": selected_traj_records,
        "mixed_train_records": mixed_train_records,
        "traj_input_records_scanned": traj_scan_stats["traj_input_records_scanned"],
        "traj_normalized_records_seen": traj_scan_stats["traj_normalized_records_seen"],
        "traj_eval_holdout_skipped": traj_scan_stats["traj_eval_holdout_skipped"],
        "traj_eval_holdout_enabled": exclude_interval_holdout,
        "traj_eval_holdout_rule": (
            f"exclude normalized trajectory rows where index % {split_interval} == 0"
            if exclude_interval_holdout
            else "disabled; trajectory source is treated as a pre-split training set"
        ),
        "reason_counter": traj_scan_stats["reason_counter"],
    }
    write_json(manifest_path, manifest)
    return manifest
