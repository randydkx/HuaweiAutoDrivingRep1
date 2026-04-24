from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import moxing as mox
from PIL import Image, ImageDraw, ImageFont, ImageOps


BOLD_FONT_PATH = "/usr/share/fonts/urw-base35/NimbusSans-Bold.otf"
REGULAR_FONT_PATH = "/usr/share/fonts/urw-base35/NimbusSans-Regular.otf"
DEFAULT_DATASET_CANDIDATES = [
    "/cache/output/qwen_coc_new_run/swift_data/navsim_traj_85k.eval.trajectory_eval.eval.jsonl",
    "/home/ma-user/work/data/navsim_traj_85k.eval.trajectory_eval.eval.jsonl",
    "/home/ma-user/work/data/navsim_traj_85k.eval.jsonl",
]

POINT_PATTERN = re.compile(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)")
NUMBER_PATTERN = re.compile(r"[+-]?\d+(?:\.\d+)?")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = BOLD_FONT_PATH if bold else REGULAR_FONT_PATH
    try:
        return ImageFont.truetype(font_path, size)
    except OSError:
        return ImageFont.load_default()


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    words = text.split()
    if not words:
        return [""]

    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def load_rgb_image(path: str) -> Image.Image:
    if path.startswith("obs://"):
        with mox.file.File(path, mode="rb") as file_obj:
            image = Image.open(BytesIO(file_obj.read()))
    else:
        image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def parse_image_field(raw_value: Any) -> List[str]:
    if isinstance(raw_value, list):
        return [str(item) for item in raw_value]
    if not isinstance(raw_value, str):
        return []

    text = raw_value.strip()
    if not text:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
            if isinstance(parsed, str):
                return [parsed]
        except Exception:
            continue
    return [text]


def parse_trajectory_text(raw_value: str) -> List[Tuple[float, float]]:
    tuple_matches = POINT_PATTERN.findall(raw_value)
    if tuple_matches:
        return [(float(x), float(y)) for x, y in tuple_matches]

    if ":" in raw_value:
        raw_value = raw_value.split(":", 1)[1]

    values = [float(number) for number in NUMBER_PATTERN.findall(raw_value)]
    if len(values) % 2 != 0:
        raise ValueError(f"Unable to parse trajectory text: {raw_value}")
    return [(values[index], values[index + 1]) for index in range(0, len(values), 2)]


def ensure_waypoint_count(
    points: Sequence[Tuple[float, float]],
    expected_count: int = 8,
) -> List[Tuple[float, float]]:
    normalized = list(points)
    if len(normalized) >= expected_count:
        return normalized[:expected_count]
    if not normalized:
        return [(0.0, 0.0)] * expected_count
    last_point = normalized[-1]
    while len(normalized) < expected_count:
        normalized.append(last_point)
    return normalized


def resolve_prediction_reference_text(row: Dict[str, Any]) -> Tuple[str, str]:
    prediction_candidates = [
        row.get("prediction"),
        row.get("generated_answer"),
    ]
    reference_candidates = [
        row.get("reference"),
        row.get("reference_answer"),
    ]

    prediction_text = next((str(value) for value in prediction_candidates if isinstance(value, str) and value.strip()), "")
    reference_text = next((str(value) for value in reference_candidates if isinstance(value, str) and value.strip()), "")
    if not prediction_text:
        raise ValueError(f"Missing prediction trajectory text for sample {row.get('id')}")
    if not reference_text:
        raise ValueError(f"Missing reference trajectory text for sample {row.get('id')}")
    return prediction_text, reference_text


def project_point_sets(
    point_sets: Sequence[Sequence[Tuple[float, float]]],
    image_size: Tuple[int, int],
) -> Tuple[List[List[Tuple[float, float]]], Tuple[float, float]]:
    image_width, image_height = image_size
    all_points = [(0.0, 0.0)]
    for point_set in point_sets:
        all_points.extend(point_set)

    forward_indicator = 0.0
    for point_set in point_sets:
        if point_set:
            forward_indicator += point_set[-1][0]
    forward_sign = -1.0 if forward_indicator < 0 else 1.0

    normalized_points = [(point_x * forward_sign, point_y) for point_x, point_y in all_points]
    max_longitudinal = max(max(abs(point_x) for point_x, _ in normalized_points), 1.0)
    max_lateral = max(max(abs(point_y) for _, point_y in normalized_points), 1.0)

    anchor_x = image_width * 0.5
    anchor_y = image_height * 0.92
    max_vertical_span = image_height * 0.56
    max_horizontal_span = image_width * 0.29

    scale_y = max_vertical_span / max_longitudinal
    scale_x = max_horizontal_span / max_lateral

    projected_sets: List[List[Tuple[float, float]]] = []
    for point_set in point_sets:
        projected: List[Tuple[float, float]] = []
        for point_x, point_y in point_set:
            normalized_x = point_x * forward_sign
            pixel_x = anchor_x - point_y * scale_x
            pixel_y = anchor_y - normalized_x * scale_y
            projected.append((pixel_x, pixel_y))
        projected_sets.append(projected)
    return projected_sets, (anchor_x, anchor_y)


def draw_polyline(
    draw: ImageDraw.ImageDraw,
    points: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    width: int,
) -> None:
    if not points:
        return

    shadow_width = width + 8
    if len(points) > 1:
        draw.line(points, fill=(0, 0, 0, 160), width=shadow_width)
        draw.line(points, fill=color, width=width)

    for index, (pixel_x, pixel_y) in enumerate(points):
        radius = 12 if index == 0 else 9
        draw.ellipse(
            (
                pixel_x - radius,
                pixel_y - radius,
                pixel_x + radius,
                pixel_y + radius,
            ),
            fill=(0, 0, 0, 160),
        )
        inner_radius = max(radius - 3, 4)
        draw.ellipse(
            (
                pixel_x - inner_radius,
                pixel_y - inner_radius,
                pixel_x + inner_radius,
                pixel_y + inner_radius,
            ),
            fill=color,
            outline=(255, 255, 255, 220),
            width=2,
        )


def draw_header_panel(
    image: Image.Image,
    sample_index: int,
    sample_id: str,
    ade_value: Optional[float],
    image_name: str,
) -> Image.Image:
    annotated = image.convert("RGBA")
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_font = get_font(max(60, annotated.width // 28), bold=True)
    body_font = get_font(max(42, annotated.width // 38))
    small_font = get_font(max(36, annotated.width // 46))
    margin = max(34, annotated.width // 42)
    panel_width = min(int(annotated.width * 0.78), annotated.width - 2 * margin)

    ade_text = f"{ade_value:.6f}" if ade_value is not None else "N/A"
    text_items = [
        ("title", f"Sample {sample_index:03d}  ID: {sample_id}"),
        ("body", f"ADE: {ade_text}"),
        ("small", f"Image: {image_name}"),
    ]

    wrapped_items: List[Tuple[str, str]] = []
    for item_type, item_text in text_items:
        font = title_font if item_type == "title" else body_font if item_type == "body" else small_font
        for wrapped_line in wrap_text(draw, item_text, font, panel_width - 2 * margin):
            wrapped_items.append((item_type, wrapped_line))

    line_heights: List[int] = []
    for item_type, item_text in wrapped_items:
        font = title_font if item_type == "title" else body_font if item_type == "body" else small_font
        bbox = draw.textbbox((0, 0), item_text, font=font)
        line_heights.append(bbox[3] - bbox[1])

    panel_height = sum(line_heights) + (len(wrapped_items) - 1) * 14 + margin * 2
    panel_box = (margin, margin, margin + panel_width, margin + panel_height)
    draw.rounded_rectangle(panel_box, radius=30, fill=(0, 0, 0, 190))

    current_y = margin * 1.3
    for index, (item_type, item_text) in enumerate(wrapped_items):
        font = title_font if item_type == "title" else body_font if item_type == "body" else small_font
        draw.text((margin * 1.5, current_y), item_text, font=font, fill=(255, 255, 255, 255))
        current_y += line_heights[index] + 14

    return Image.alpha_composite(annotated, overlay)


def draw_text_panel(
    image: Image.Image,
    prediction_coc: str,
    reference_coc: str,
) -> Image.Image:
    annotated = image.convert("RGBA")
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_font = get_font(max(40, annotated.width // 42), bold=True)
    body_font = get_font(max(32, annotated.width // 54))
    margin = max(28, annotated.width // 48)
    panel_width = min(int(annotated.width * 0.44), annotated.width - 2 * margin)
    panel_height = int(annotated.height * 0.28)
    left = annotated.width - panel_width - margin
    top = margin
    right = left + panel_width
    bottom = top + panel_height

    draw.rounded_rectangle((left, top, right, bottom), radius=28, fill=(0, 0, 0, 192))

    sections = [
        ("Ground Truth COC", reference_coc or "N/A", (80, 255, 120, 235)),
        ("Predicted COC", prediction_coc or "N/A", (255, 64, 64, 235)),
    ]

    cursor_y = top + margin
    inner_left = left + margin
    max_text_width = panel_width - 2 * margin - 12
    for title, text, color in sections:
        draw.rounded_rectangle(
            (inner_left, cursor_y + 8, inner_left + 12, cursor_y + 40),
            radius=6,
            fill=color,
        )
        draw.text((inner_left + 24, cursor_y), title, font=title_font, fill=(255, 255, 255, 255))
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        cursor_y += (title_bbox[3] - title_bbox[1]) + 10

        wrapped_lines = wrap_text(draw, text, body_font, max_text_width)
        for line in wrapped_lines:
            draw.text((inner_left + 6, cursor_y), line, font=body_font, fill=(235, 235, 235, 255))
            line_bbox = draw.textbbox((0, 0), line, font=body_font)
            cursor_y += (line_bbox[3] - line_bbox[1]) + 6
        cursor_y += 14

    return Image.alpha_composite(annotated, overlay)


def draw_legend_panel(image: Image.Image) -> Image.Image:
    annotated = image.convert("RGBA")
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin = max(34, annotated.width // 42)
    legend_font = get_font(max(40, annotated.width // 44), bold=True)
    box_width = max(720, annotated.width // 2)
    box_height = max(170, annotated.height // 7)
    left = margin
    top = annotated.height - box_height - margin
    right = min(left + box_width, annotated.width - margin)
    bottom = top + box_height

    draw.rounded_rectangle((left, top, right, bottom), radius=28, fill=(0, 0, 0, 190))

    legend_rows = [
        ("Prediction", (255, 64, 64, 235)),
        ("Ground Truth", (80, 255, 120, 235)),
    ]
    row_height = (bottom - top) / len(legend_rows)
    for index, (label, color) in enumerate(legend_rows):
        row_y = top + row_height * index + row_height / 2
        line_left = left + 36
        line_right = line_left + 120
        draw.line(
            [(line_left, row_y), (line_right, row_y)],
            fill=(0, 0, 0, 160),
            width=20,
        )
        draw.line(
            [(line_left, row_y), (line_right, row_y)],
            fill=color,
            width=12,
        )
        draw.text(
            (line_right + 28, row_y - legend_font.size * 0.55),
            label,
            font=legend_font,
            fill=(255, 255, 255, 255),
        )

    return Image.alpha_composite(annotated, overlay)


def annotate_image(
    image: Image.Image,
    prediction_points: Sequence[Tuple[float, float]],
    reference_points: Sequence[Tuple[float, float]],
    sample_index: int,
    sample_id: str,
    ade_value: Optional[float],
    image_name: str,
    prediction_coc: str = "",
    reference_coc: str = "",
) -> Image.Image:
    annotated = draw_header_panel(
        image=image,
        sample_index=sample_index,
        sample_id=sample_id,
        ade_value=ade_value,
        image_name=image_name,
    )
    annotated = draw_text_panel(
        annotated,
        prediction_coc=prediction_coc,
        reference_coc=reference_coc,
    )
    annotated = draw_legend_panel(annotated)

    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    region_left = int(annotated.width * 0.16)
    region_top = int(annotated.height * 0.32)
    region_right = int(annotated.width * 0.84)
    region_bottom = int(annotated.height * 0.95)
    draw.rounded_rectangle(
        (region_left, region_top, region_right, region_bottom),
        radius=30,
        outline=(255, 255, 255, 90),
        width=3,
        fill=(0, 0, 0, 40),
    )

    projected_sets, origin_pixel = project_point_sets(
        [prediction_points, reference_points],
        annotated.size,
    )
    prediction_pixels, reference_pixels = projected_sets

    origin_radius = 14
    draw.ellipse(
        (
            origin_pixel[0] - origin_radius,
            origin_pixel[1] - origin_radius,
            origin_pixel[0] + origin_radius,
            origin_pixel[1] + origin_radius,
        ),
        fill=(255, 255, 255, 220),
        outline=(0, 0, 0, 180),
        width=3,
    )

    draw_polyline(draw, reference_pixels, (80, 255, 120, 235), width=12)
    draw_polyline(draw, prediction_pixels, (255, 64, 64, 235), width=12)

    return Image.alpha_composite(annotated, overlay).convert("RGB")


def resolve_dataset_jsonl_path(dataset_jsonl_path: Optional[str]) -> Optional[Path]:
    candidates: List[str] = []
    if dataset_jsonl_path:
        candidates.append(dataset_jsonl_path)
    candidates.extend(DEFAULT_DATASET_CANDIDATES)
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            return path
    return None


def load_dataset_index(
    dataset_jsonl_path: Optional[Path],
    target_ids: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    if dataset_jsonl_path is None:
        return {}

    remaining_ids = set(target_ids)
    dataset_index: Dict[str, Dict[str, Any]] = {}
    with dataset_jsonl_path.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not remaining_ids:
                break
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            sample_id = str(record.get("id", ""))
            if sample_id in remaining_ids:
                dataset_index[sample_id] = record
                remaining_ids.remove(sample_id)
    return dataset_index


def build_manifest_record(
    sample_index: int,
    row: Dict[str, Any],
    image_path: str,
    output_path: Path,
    dataset_record: Optional[Dict[str, Any]],
    prediction_point_count: int,
    reference_point_count: int,
) -> Dict[str, Any]:
    dataset_image_path = None
    image_matches_dataset = None
    if dataset_record is not None:
        dataset_images = parse_image_field(dataset_record.get("image"))
        dataset_image_path = dataset_images[0] if dataset_images else None
        image_matches_dataset = dataset_image_path == image_path

    ade_value = row.get("ade", "")
    return {
        "sample_index": sample_index,
        "id": row.get("id"),
        "evaluation_label": row.get("evaluation_label"),
        "ade": float(ade_value) if ade_value not in ("", None) else None,
        "image_path": image_path,
        "output_path": str(output_path),
        "dataset_record_found": dataset_record is not None,
        "dataset_image_path": dataset_image_path,
        "image_matches_dataset": image_matches_dataset,
        "prediction_coc": row.get("prediction_coc"),
        "reference_coc": row.get("reference_coc"),
        "prediction_point_count": prediction_point_count,
        "reference_point_count": reference_point_count,
    }


def load_jsonl_rows(jsonl_file: Path, n_sample: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with jsonl_file.open("r", encoding="utf-8") as file_obj:
        for _, line in zip(range(n_sample), file_obj):
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def export_trajectory_overlays(
    csv_path: str,
    output_dir: str,
    n_sample: int = 10,
    dataset_jsonl_path: Optional[str] = None,
    jsonl_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    output_directory = Path(output_dir).expanduser()
    ensure_dir(output_directory)

    csv_file: Optional[Path] = None
    if jsonl_path:
        rows = load_jsonl_rows(Path(jsonl_path).expanduser(), n_sample)
    else:
        csv_file = Path(csv_path).expanduser()
        with csv_file.open("r", encoding="utf-8", newline="") as file_obj:
            reader = csv.DictReader(file_obj)
            rows = [row for _, row in zip(range(n_sample), reader)]

    if not rows:
        source_name = jsonl_path or str(csv_file)
        raise ValueError(f"No rows were loaded from {source_name}")

    resolved_dataset_path = resolve_dataset_jsonl_path(dataset_jsonl_path)
    dataset_index = load_dataset_index(resolved_dataset_path, [str(row.get("id", "")) for row in rows])

    manifest: List[Dict[str, Any]] = []
    for sample_index, row in enumerate(rows):
        sample_id = str(row.get("id", f"sample_{sample_index:03d}"))
        image_paths = parse_image_field(row.get("image"))
        if not image_paths:
            raise ValueError(f"No image path found for sample {sample_id}")

        image_path = image_paths[0]
        prediction_text, reference_text = resolve_prediction_reference_text(row)
        prediction_points = ensure_waypoint_count(parse_trajectory_text(prediction_text), expected_count=8)
        reference_points = ensure_waypoint_count(parse_trajectory_text(reference_text), expected_count=8)
        ade_raw = row.get("ade")
        ade_value = float(ade_raw) if ade_raw not in ("", None) else None

        annotated = annotate_image(
            image=load_rgb_image(image_path),
            prediction_points=prediction_points,
            reference_points=reference_points,
            sample_index=sample_index,
            sample_id=sample_id,
            ade_value=ade_value,
            image_name=Path(image_path).name,
            prediction_coc=str(row.get("prediction_coc", "")),
            reference_coc=str(row.get("reference_coc", "")),
        )

        output_path = output_directory / f"{sample_index:03d}_{sample_id}.png"
        annotated.save(output_path)

        dataset_record = dataset_index.get(sample_id)
        manifest_record = build_manifest_record(
            sample_index=sample_index,
            row=row,
            image_path=image_path,
            output_path=output_path,
            dataset_record=dataset_record,
            prediction_point_count=len(prediction_points),
            reference_point_count=len(reference_points),
        )
        manifest.append(manifest_record)
        print(f"[{sample_index + 1}/{len(rows)}] saved {output_path}")

    manifest_path = output_directory / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file_obj:
        json.dump(
            {
                "csv_path": str(csv_file) if csv_file is not None else None,
                "jsonl_path": str(Path(jsonl_path).expanduser()) if jsonl_path else None,
                "dataset_jsonl_path": str(resolved_dataset_path) if resolved_dataset_path else None,
                "n_sample": len(manifest),
                "items": manifest,
            },
            file_obj,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved {len(manifest)} annotated images to {output_directory}")
    print(f"Manifest written to {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trajectory overlays from a W&B CSV evaluation export.")
    parser.add_argument("--csv-path", default="", help="Path to the W&B CSV export.")
    parser.add_argument("--output-dir", required=True, help="Directory for generated images.")
    parser.add_argument("--n-sample", type=int, default=100, help="Number of leading samples to render.")
    parser.add_argument(
        "--jsonl-path",
        default="",
        help="Optional generation jsonl path. When provided, use jsonl rows instead of CSV rows.",
    )
    parser.add_argument(
        "--dataset-jsonl-path",
        default="",
        help="Optional dataset jsonl path for id/image consistency checking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_trajectory_overlays(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        n_sample=args.n_sample,
        dataset_jsonl_path=args.dataset_jsonl_path or None,
        jsonl_path=args.jsonl_path or None,
    )


if __name__ == "__main__":
    main()
