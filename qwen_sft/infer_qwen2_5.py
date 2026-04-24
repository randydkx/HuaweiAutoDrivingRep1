import json
import logging
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import warnings
warnings.filterwarnings("ignore")
import moxing as mox
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

from metrics.metric import parse_planning_output


DATA_PATH = "/home/ma-user/work/data/navsim_coc_12631.jsonl"
MODEL_PATH = "/home/ma-user/work/model/qwen2_5_vl_7b/qwen/Qwen2.5-VL-7B-Instruct"
OUTPUT_PATH = "./fusion_result.jsonl"
VISUALIZATION_DIR = "./output/annotated_images"
USER_PROMPT_PREFIX = "Here is front views of a driving vehicle:\n<image>\n"
MAX_NEW_TOKENS = 2048
MAX_COC_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.8
MAX_SAMPLES: Optional[int] = 100
DEFAULT_WAYPOINT_COUNT = 12
PLANNING_HORIZON_SECONDS = 4.0
STRAIGHT_LATERAL_TOLERANCE = 0.35
TURN_MIN_FINAL_LATERAL_OFFSET = 1.00

INSTRUCTIONS = [
    "coc:Keep straight, for maintaining normal driving.\ntrajectory:0.00,0.00,0.90,0.00,1.80,0.00,2.80,0.00,3.90,0.00,5.10,0.00,6.40,0.00,7.80,0.00,9.30,0.00,10.90,0.00,12.60,0.00,14.40,0.00",
    "coc:Slow down, for yielding to a pedestrian near the lane ahead.\ntrajectory:0.00,0.00,0.70,0.02,1.35,0.03,1.95,0.05,2.50,0.07,3.00,0.08,3.45,0.09,3.85,0.10,4.20,0.10,4.50,0.10,4.75,0.10,4.95,0.10",
]

PROMPT1_TEMPLATE = """# Role
You are an autonomous driving visual perception expert. You will be provided with a keyframe image from an autonomous driving scenario, and your task is to identify key components in the scene that affect driving decisions.

# Input Data
- Image: The current single keyframe from the front-facing camera.
- Navigation Info: {navigation}
- Auxiliary User Context:
{user_question}

# Task
Please observe the image and extract key environmental information following the steps below:

Step 0: Lane and Road Structure
- Lane Line Type: ___ (Solid / Dashed / None)
- Ego-vehicle Lane: ___ (Leftmost / Middle / Rightmost / Single lane)
- Road Boundary: ___ (Guardrail / Curb / Greenbelt)

Step 1: Key Dynamic Objects
- Lead Vehicle Info: ___ (Position: Same lane / Left / Right; Status: Stationary / Moving / Decelerating; Distance: Close / Medium / Far)
- Other Vehicles: ___ (Adjacent vehicles, oncoming vehicles, and whether there is a cut-in risk)
- Vulnerable Road Users (VRUs): ___ (Pedestrians / Bicycles, and whether they are on the ego-vehicle's path)

Step 2: Traffic Facilities and Obstacles
- Traffic Lights/Signs: ___ (Color / Content, and whether they restrict passage)
- Road Obstacles: ___ (Traffic cones / Construction / Debris, and whether they block the path)

Step 3: Perception Summary
- Main Risk Sources: ___ (Select 1-2 targets from the above that most significantly affect driving decisions)
- Road Passability: ___ (Clear / Congested / Blocked)

# Constraints
- Base your analysis primarily on the visible content of the image. Use the auxiliary user context only as supplementary task background.
- Do not make assumptions about occluded or unseen areas.
- If a specific type of target is not observed, fill in "None".
- Maintain a clear and structured output format for easy reference in subsequent tasks."""

PROMPT2_TEMPLATE = """# Role
You are an autonomous driving planning and control expert. You will be provided with the ego-vehicle's motion state data, and your task is to analyze the current driving intention.

# Input Data
- Original User Question:
{user_question}
- Navigation Command: {navigation}
- Current Position: {current_position}
- Current Velocity Vector (m/s): {current_velocity}
- Current Acceleration Vector (m/s²): {current_acceleration}
- Kinematic Prior Speed Sequence (m/s): {speed_sequence}
- Kinematic Prior Acceleration Sequence (m/s²): {acceleration_sequence}
- Kinematic Prior Trajectory Points (x, y): {trajectory_points}

# Task
Please analyze the data trends and infer the driving behavior following the steps below. The kinematic prior trajectory is only a physics-based reference derived from current state, not ground truth.

Step 0: Longitudinal Behavior Analysis
- Speed Trend: ___ (Accelerating / Constant / Decelerating / Stopped)
- Acceleration Characteristics: ___ (Positive / Negative / Near zero, and magnitude of variation)
- Longitudinal Intent: ___ (Car-following / Free driving / Braking to stop / Starting)

Step 1: Lateral Behavior Analysis
- Trajectory Offset: ___ (Based on changes in y values, determine Left / Right / Keeping straight)
- Heading Change: ___ (Based on slope of x,y trajectory, determine whether turning)
- Lateral Intent: ___ (Lane keeping / Lane change / Turning / Obstacle avoidance)

Step 2: Integrated Decision Conclusion
- Lateral Decision: ___ (Keep straight / Lane change left / Lane change right / Turn left / Turn right)
- Longitudinal Decision: ___ (Accelerate / Decelerate / Stop / Maintain speed)
- Decision Urgency: ___ (High / Medium / Low, based on absolute acceleration magnitude)

# Constraints
- Infer conclusions strictly from the provided data trends and the user question context.
- If changes in trajectory y values are minimal, treat as "keeping straight".
- Output conclusions explicitly and in a structured format for downstream text generation."""

PROMPT3_TEMPLATE = """# Role
You are an autonomous driving safety expert. You will receive two analysis reports: ['Visual Component Analysis'] and ['Kinematic Decision Analysis']. Your task is to combine both and generate the final planning data.

# Original User Question
{user_question}

# Input Data
- Visual Component Analysis Result:
{visual_analysis}
- Kinematic Decision Analysis Result:
{kinematic_analysis}

# Output Style Context
The final data should follow the same style as these examples:
{instructions_context}

# Task
Based on the visual scene and ego behavior, infer the most reasonable driving rationale and generate the final planning output directly.

# Alignment Check
Check alignment between CoC and trajectory before answering.
Ensure the trajectory is consistent with the high-level intent described by CoC.
If CoC implies straight driving, the trajectory should remain near-linear with minimal lateral deviation.
If CoC implies turning left or right, the lateral displacement should evolve smoothly toward the corresponding side.
If you detect a mismatch, minimally adjust the trajectory to make it consistent with the CoC.

# Required Output Format
Output exactly two lines and nothing else:
coc:<one short English sentence>
trajectory:<x1,y1,x2,y2,...>

# Constraints
- Keep the wording consistent with the output style examples.
- The `coc:` sentence must be English, concise, and within 30 words.
- The `trajectory:` line must contain exactly {waypoint_count} trajectory points in ego-relative coordinates.
- Use the current position as the first trajectory point or keep it numerically very close.
- Generate a smooth, physically plausible future trajectory for about {planning_horizon_seconds:.1f} seconds.
- Do not output explanations, markdown, numbering, or any extra text."""

NAVIGATION_PATTERN = re.compile(r"The navigation information is:\s*(.+)", re.IGNORECASE)
POSITION_PATTERN = re.compile(r"The current position is\s*\(([^)]+)\)", re.IGNORECASE)
VELOCITY_PATTERN = re.compile(r"Current velocity is:\s*\(([^)]+)\)", re.IGNORECASE)
ACCELERATION_PATTERN = re.compile(r"current accelerate is:\s*\(([^)]+)\)", re.IGNORECASE)
TRAJECTORY_PATTERN = re.compile(r"trajectory:([^\n]+)", re.IGNORECASE)
WAYPOINT_COUNT_PATTERN = re.compile(r"(\d+)\s+new\s+waypoints", re.IGNORECASE)
CANDIDATE_COC_PATTERN = re.compile(r"coc\s*:\s*(.+)", re.IGNORECASE)


def setup_logger(log_dir: str = "./infer_logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "infer.log")
    log_format = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.handlers = []
    root_logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(log_format)
    root_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_format)
    root_logger.addHandler(console_handler)
    return logging.getLogger("Qwen-VL-Infer")


logger = setup_logger()


def load_image(image_path: str) -> Image.Image:
    if image_path.startswith("obs://"):
        with mox.file.File(image_path, "rb") as file_obj:
            return Image.open(file_obj).convert("RGB")
    return Image.open(image_path).convert("RGB")


def load_model_and_processor(model_path: str):
    logger.info("开始加载模型和处理器: %s", model_path)
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="right",
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2",
    )
    model.eval()
    logger.info("模型和处理器加载完成")
    return processor, model


def normalize_image_paths(image_paths: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if image_paths is None:
        return []
    if isinstance(image_paths, str):
        return [image_paths]
    return [path for path in image_paths if path]


def load_jsonl_records(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue
            records.append(json.loads(stripped_line))
            if max_samples is not None and len(records) >= max_samples:
                break
    logger.info("从 %s 读取了 %s 条样本", file_path, len(records))
    return records


def infer_qwen_vl(
    processor,
    model,
    prompt: str,
    image_paths: Optional[Union[str, Sequence[str]]] = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
) -> str:
    normalized_paths = normalize_image_paths(image_paths)
    logger.info("=== 开始推理 ===")
    logger.info("图片数量: %s", len(normalized_paths))
    logger.info("Prompt预览: %s", prompt[:300].replace("\n", " "))

    images = [load_image(path) for path in normalized_paths]
    content: List[Dict[str, Any]] = []
    for image in images:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    processor_kwargs: Dict[str, Any] = {"text": text, "return_tensors": "pt"}
    if images:
        processor_kwargs["images"] = images

    inputs = processor(**processor_kwargs).to("npu")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    response = processor.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    logger.info("模型回答: %s", response)
    return response


def extract_first(pattern: re.Pattern[str], text: str, default: str = "None") -> str:
    match = pattern.search(text)
    if not match:
        return default
    return match.group(1).strip()


def parse_vector(raw_value: str) -> Tuple[float, float]:
    parts = [part.strip() for part in raw_value.split(",") if part.strip()]
    if len(parts) != 2:
        return 0.0, 0.0
    return float(parts[0]), float(parts[1])


def parse_trajectory(raw_value: str) -> List[Tuple[float, float]]:
    if raw_value == "None":
        return []
    values = [float(part.strip()) for part in raw_value.split(",") if part.strip()]
    if len(values) % 2 != 0:
        raise ValueError(f"trajectory字段无法解析: {raw_value}")
    return [(values[index], values[index + 1]) for index in range(0, len(values), 2)]


def vector_norm(vector: Tuple[float, float]) -> float:
    return (vector[0] ** 2 + vector[1] ** 2) ** 0.5


def point_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5


def ensure_current_position(
    current_position: Tuple[float, float],
    trajectory_points: List[Tuple[float, float]],
    tolerance: float = 1e-4,
) -> List[Tuple[float, float]]:
    if not trajectory_points:
        return [current_position]
    if point_distance(current_position, trajectory_points[0]) <= tolerance:
        return trajectory_points
    return [current_position] + trajectory_points


def compute_speed_sequence(
    current_velocity: Tuple[float, float],
    trajectory_points: List[Tuple[float, float]],
    horizon_seconds: float = 4.0,
) -> List[float]:
    if len(trajectory_points) <= 1:
        return [vector_norm(current_velocity)]

    dt = horizon_seconds / max(len(trajectory_points) - 1, 1)
    speeds = [vector_norm(current_velocity)]
    for previous_point, current_point in zip(trajectory_points, trajectory_points[1:]):
        speeds.append(point_distance(previous_point, current_point) / dt)
    return speeds


def compute_acceleration_sequence(
    current_acceleration: Tuple[float, float],
    speed_sequence: List[float],
    horizon_seconds: float = 4.0,
) -> List[float]:
    if len(speed_sequence) <= 1:
        return [vector_norm(current_acceleration)]

    dt = horizon_seconds / max(len(speed_sequence) - 1, 1)
    accelerations = [vector_norm(current_acceleration)]
    for previous_speed, current_speed in zip(speed_sequence, speed_sequence[1:]):
        accelerations.append((current_speed - previous_speed) / dt)
    return accelerations


def format_float(value: float) -> str:
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text


def format_vector(vector: Tuple[float, float]) -> str:
    return f"({format_float(vector[0])}, {format_float(vector[1])})"


def format_sequence(values: Sequence[float]) -> str:
    return ", ".join(format_float(value) for value in values) if values else "None"


def format_points(points: Sequence[Tuple[float, float]]) -> str:
    return ", ".join(format_vector(point) for point in points) if points else "None"


def serialize_trajectory_points(points: Sequence[Tuple[float, float]]) -> str:
    values: List[str] = []
    for point_x, point_y in points:
        values.append(format_float(point_x))
        values.append(format_float(point_y))
    return ",".join(values)


def indent_block(text: str, prefix: str = "  ") -> str:
    stripped_text = text.strip()
    if not stripped_text:
        return f"{prefix}None"
    return "\n".join(f"{prefix}{line}" for line in stripped_text.splitlines())


def ensure_output_directory(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)


def get_font(font_size: int) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def sanitize_filename(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "sample"


def normalize_coc_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip())
    if normalized and normalized[-1] not in ".!?":
        normalized += "."
    return normalized


def extract_waypoint_count(user_question: str, default_count: int = DEFAULT_WAYPOINT_COUNT) -> int:
    match = WAYPOINT_COUNT_PATTERN.search(user_question)
    if not match:
        return default_count
    return max(int(match.group(1)), 2)


def infer_lateral_bias(navigation: str) -> float:
    normalized = navigation.lower()
    if "left" in normalized:
        return 0.18
    if "right" in normalized:
        return -0.18
    return 0.0


def infer_motion_intent_from_coc(coc_text: str) -> str:
    normalized = coc_text.lower()
    if "left" in normalized:
        return "left"
    if "right" in normalized:
        return "right"
    if any(keyword in normalized for keyword in ("straight", "keep straight", "keep lane", "normal driving")):
        return "straight"
    return "other"


def build_kinematic_prior_trajectory(
    current_position: Tuple[float, float],
    current_velocity: Tuple[float, float],
    current_acceleration: Tuple[float, float],
    navigation: str,
    waypoint_count: int,
    horizon_seconds: float = PLANNING_HORIZON_SECONDS,
) -> List[Tuple[float, float]]:
    dt = horizon_seconds / max(waypoint_count - 1, 1)
    lateral_bias = infer_lateral_bias(navigation)
    position_x, position_y = current_position
    velocity_x, velocity_y = current_velocity
    acceleration_x, acceleration_y = current_acceleration
    points: List[Tuple[float, float]] = []

    for step in range(waypoint_count):
        time_value = step * dt
        point_x = position_x + velocity_x * time_value + 0.5 * acceleration_x * (time_value ** 2)
        point_y = position_y + velocity_y * time_value + 0.5 * (acceleration_y + lateral_bias) * (time_value ** 2)
        points.append((point_x, point_y))
    return ensure_current_position(current_position, points)


def resample_trajectory_points(
    points: Sequence[Tuple[float, float]],
    target_count: int,
) -> List[Tuple[float, float]]:
    if not points:
        return []
    if len(points) == target_count:
        return list(points)
    if len(points) == 1:
        return [points[0] for _ in range(target_count)]

    resampled: List[Tuple[float, float]] = []
    last_index = len(points) - 1
    for index in range(target_count):
        position = index * last_index / max(target_count - 1, 1)
        lower = int(position)
        upper = min(lower + 1, last_index)
        ratio = position - lower
        lower_x, lower_y = points[lower]
        upper_x, upper_y = points[upper]
        point_x = lower_x + (upper_x - lower_x) * ratio
        point_y = lower_y + (upper_y - lower_y) * ratio
        resampled.append((point_x, point_y))
    return resampled


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def align_trajectory_with_coc(
    coc_text: str,
    trajectory_points: Sequence[Tuple[float, float]],
    current_position: Tuple[float, float],
) -> List[Tuple[float, float]]:
    if not trajectory_points:
        return []

    motion_intent = infer_motion_intent_from_coc(coc_text)
    baseline_y = current_position[1]
    aligned_points: List[Tuple[float, float]] = []
    point_count = len(trajectory_points)

    for index, (point_x, point_y) in enumerate(trajectory_points):
        progress = index / max(point_count - 1, 1)
        lateral_offset = point_y - baseline_y

        if motion_intent == "straight":
            compressed_offset = lateral_offset * 0.25
            adjusted_y = baseline_y + clamp(
                compressed_offset,
                -STRAIGHT_LATERAL_TOLERANCE,
                STRAIGHT_LATERAL_TOLERANCE,
            )
        elif motion_intent == "left":
            minimum_offset = TURN_MIN_FINAL_LATERAL_OFFSET * (progress ** 1.5)
            adjusted_offset = max(lateral_offset, minimum_offset)
            adjusted_y = baseline_y + adjusted_offset
        elif motion_intent == "right":
            minimum_offset = -TURN_MIN_FINAL_LATERAL_OFFSET * (progress ** 1.5)
            adjusted_offset = min(lateral_offset, minimum_offset)
            adjusted_y = baseline_y + adjusted_offset
        else:
            adjusted_y = point_y

        aligned_points.append((point_x, adjusted_y))

    return aligned_points


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]

    lines: List[str] = []
    current_line = words[0]
    for word in words[1:]:
        candidate = f"{current_line} {word}"
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current_line = candidate
        else:
            lines.append(current_line)
            current_line = word
    lines.append(current_line)
    return lines


def project_trajectory_to_image(
    trajectory_points: Sequence[Tuple[float, float]],
    image_size: Tuple[int, int],
) -> List[Tuple[float, float]]:
    if not trajectory_points:
        return []

    image_width, image_height = image_size
    origin_x, origin_y = trajectory_points[0]
    forward_sign = -1.0 if trajectory_points[-1][0] < origin_x else 1.0

    normalized_points: List[Tuple[float, float]] = []
    for point_x, point_y in trajectory_points:
        longitudinal = (point_x - origin_x) * forward_sign
        lateral = point_y - origin_y
        normalized_points.append((longitudinal, lateral))

    max_longitudinal = max(max(point[0] for point in normalized_points), 1.0)
    max_lateral = max(max(abs(point[1]) for point in normalized_points), 1.0)

    anchor_x = image_width * 0.5
    anchor_y = image_height * 0.9
    max_vertical_span = image_height * 0.4
    max_horizontal_span = image_width * 0.22
    scale_y = max_vertical_span / max_longitudinal
    scale_x = max_horizontal_span / max_lateral

    pixel_points: List[Tuple[float, float]] = []
    for longitudinal, lateral in normalized_points:
        pixel_x = anchor_x - lateral * scale_x
        pixel_y = anchor_y - longitudinal * scale_y
        pixel_points.append((pixel_x, pixel_y))
    return pixel_points


def draw_trajectory_overlay(
    draw: ImageDraw.ImageDraw,
    trajectory_pixels: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int, int],
) -> None:
    if not trajectory_pixels:
        return

    if len(trajectory_pixels) > 1:
        draw.line(trajectory_pixels, fill=color, width=7)

    for index, (pixel_x, pixel_y) in enumerate(trajectory_pixels):
        radius = 9 if index == 0 else 7
        draw.ellipse(
            (pixel_x - radius, pixel_y - radius, pixel_x + radius, pixel_y + radius),
            fill=color,
            outline=(255, 255, 255, 220),
            width=2,
        )


# 调整标注大小
def draw_text_panel(
    image: Image.Image,
    generated_coc: str,
    sample_id: str,
) -> Image.Image:
    annotated = image.convert("RGBA")
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_font = get_font(max(30, annotated.width // 28))
    text_font = get_font(max(24, annotated.width // 36))
    margin = max(28, annotated.width // 36)
    panel_width = min(int(annotated.width * 0.72), annotated.width - 2 * margin)
    text_lines = [f"Sample: {sample_id}", f"CoC: {generated_coc}"]

    wrapped_lines: List[str] = []
    for index, line in enumerate(text_lines):
        font = title_font if index == 0 else text_font
        wrapped_lines.extend(wrap_text(draw, line, font, panel_width - 2 * margin))

    line_heights: List[int] = []
    for index, line in enumerate(wrapped_lines):
        font = title_font if index == 0 else text_font
        bbox = draw.textbbox((0, 0), line, font=font)
        line_heights.append(bbox[3] - bbox[1])

    panel_height = sum(line_heights) + (len(wrapped_lines) - 1) * 14 + margin * 2
    panel_box = (margin, margin, margin + panel_width, margin + panel_height)
    draw.rounded_rectangle(panel_box, radius=24, fill=(0, 0, 0, 185))

    current_y = margin * 2
    for index, line in enumerate(wrapped_lines):
        font = title_font if index == 0 else text_font
        draw.text((margin * 2, current_y), line, font=font, fill=(255, 255, 255, 255))
        current_y += line_heights[index] + 14

    return Image.alpha_composite(annotated, overlay)


def annotate_image(
    image: Image.Image,
    trajectory_points: Sequence[Tuple[float, float]],
    generated_coc: str,
    sample_id: str,
) -> Image.Image:
    annotated = draw_text_panel(image, generated_coc, sample_id)
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    trajectory_pixels = project_trajectory_to_image(trajectory_points, annotated.size)
    if trajectory_pixels:
        region_top = int(annotated.height * 0.45)
        draw.rounded_rectangle(
            (int(annotated.width * 0.18), region_top, int(annotated.width * 0.82), int(annotated.height * 0.95)),
            radius=24,
            outline=(255, 255, 255, 70),
            width=2,
            fill=(0, 0, 0, 35),
        )
        draw_trajectory_overlay(draw, trajectory_pixels, (255, 0, 0, 230))

    return Image.alpha_composite(annotated, overlay).convert("RGB")


def save_annotated_images(
    sample: Dict[str, Any],
    generated_coc: str,
    trajectory_points: Sequence[Tuple[float, float]],
    output_dir: str = VISUALIZATION_DIR,
) -> List[str]:
    ensure_output_directory(output_dir)
    saved_paths: List[str] = []
    sample_id = sanitize_filename(str(sample["id"]))

    for image_index, image_path in enumerate(sample["image_paths"], start=1):
        original_image = load_image(image_path)
        annotated_image = annotate_image(
            image=original_image,
            trajectory_points=trajectory_points,
            generated_coc=generated_coc,
            sample_id=sample_id,
        )

        extension = os.path.splitext(os.path.basename(image_path))[1].lower() or ".jpg"
        if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
            extension = ".jpg"
        output_filename = f"{sample_id}_{image_index:02d}{extension}"
        output_path = os.path.join(output_dir, output_filename)
        annotated_image.save(output_path)
        saved_paths.append(output_path)
        logger.info("样本 %s 标注图已保存: %s", sample["id"], output_path)

    return saved_paths


def clean_user_question(text: str) -> str:
    if text.startswith(USER_PROMPT_PREFIX):
        return text[len(USER_PROMPT_PREFIX):].strip()
    return text.replace(USER_PROMPT_PREFIX, "", 1).strip()


def build_instructions_context(instructions: Iterable[str]) -> str:
    examples = [f"Example {index}:\n{item}" for index, item in enumerate(instructions, start=1)]
    return indent_block("\n\n".join(examples))


def extract_coc_candidate(text: str) -> str:
    match = CANDIDATE_COC_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    lines = [line.strip(" -") for line in text.splitlines() if line.strip()]
    return lines[0] if lines else "Keep straight, for maintaining normal driving."


def parse_generated_planning_result(raw_text: str, sample: Dict[str, Any]) -> Dict[str, Any]:
    parsed_output = parse_planning_output(raw_text)
    if parsed_output["is_valid"]:
        coc_text = normalize_coc_text(str(parsed_output["coc"]))
        trajectory_points = resample_trajectory_points(
            ensure_current_position(sample["current_position"], list(parsed_output["trajectory"])),
            sample["waypoint_count"],
        )
    else:
        coc_text = normalize_coc_text(extract_coc_candidate(raw_text))
        trajectory_points = sample["kinematic_prior_points"]

    trajectory_points = ensure_current_position(sample["current_position"], list(trajectory_points))
    trajectory_points = resample_trajectory_points(trajectory_points, sample["waypoint_count"])
    aligned_trajectory_points = align_trajectory_with_coc(
        coc_text=coc_text,
        trajectory_points=trajectory_points,
        current_position=sample["current_position"],
    )
    if aligned_trajectory_points != trajectory_points:
        logger.info("样本 %s 轨迹已按CoC意图对齐", sample["id"])
    trajectory_points = aligned_trajectory_points
    trajectory_text = serialize_trajectory_points(trajectory_points)
    return {
        "coc": coc_text,
        "trajectory_points": trajectory_points,
        "trajectory_text": trajectory_text,
        "value": f"coc:{coc_text}\ntrajectory:{trajectory_text}",
    }


def parse_source_record(record: Dict[str, Any]) -> Dict[str, Any]:
    conversations = record.get("conversations", [])
    human_text = next((item.get("value", "") for item in conversations if item.get("from") == "human"), "")
    user_question = clean_user_question(human_text)

    navigation = extract_first(NAVIGATION_PATTERN, user_question)
    current_position = parse_vector(extract_first(POSITION_PATTERN, user_question, "0.00,0.00"))
    current_velocity = parse_vector(extract_first(VELOCITY_PATTERN, user_question, "0.00,0.00"))
    current_acceleration = parse_vector(extract_first(ACCELERATION_PATTERN, user_question, "0.00,0.00"))
    waypoint_count = extract_waypoint_count(user_question)
    kinematic_prior_points = build_kinematic_prior_trajectory(
        current_position=current_position,
        current_velocity=current_velocity,
        current_acceleration=current_acceleration,
        navigation=navigation,
        waypoint_count=waypoint_count,
    )
    speed_sequence = compute_speed_sequence(current_velocity, kinematic_prior_points)
    acceleration_sequence = compute_acceleration_sequence(current_acceleration, speed_sequence)

    return {
        "datasource": record.get("datasource"),
        "id": record.get("id"),
        "image_paths": normalize_image_paths(record.get("image")),
        "user_question": user_question,
        "navigation": navigation,
        "current_position": current_position,
        "current_velocity": current_velocity,
        "current_acceleration": current_acceleration,
        "waypoint_count": waypoint_count,
        "kinematic_prior_points": kinematic_prior_points,
        "speed_sequence": speed_sequence,
        "acceleration_sequence": acceleration_sequence,
    }


def build_prompt1(sample: Dict[str, Any]) -> str:
    return PROMPT1_TEMPLATE.format(
        navigation=sample["navigation"],
        user_question=indent_block(sample["user_question"]),
    )


def build_prompt2(sample: Dict[str, Any]) -> str:
    return PROMPT2_TEMPLATE.format(
        user_question=indent_block(sample["user_question"]),
        navigation=sample["navigation"],
        current_position=format_vector(sample["current_position"]),
        current_velocity=format_vector(sample["current_velocity"]),
        current_acceleration=format_vector(sample["current_acceleration"]),
        speed_sequence=format_sequence(sample["speed_sequence"]),
        acceleration_sequence=format_sequence(sample["acceleration_sequence"]),
        trajectory_points=format_points(sample["kinematic_prior_points"]),
    )


def build_prompt3(
    sample: Dict[str, Any],
    visual_analysis: str,
    kinematic_analysis: str,
    instructions_context: str,
) -> str:
    return PROMPT3_TEMPLATE.format(
        user_question=indent_block(sample["user_question"]),
        visual_analysis=indent_block(visual_analysis),
        kinematic_analysis=indent_block(kinematic_analysis),
        instructions_context=instructions_context,
        waypoint_count=sample["waypoint_count"],
        planning_horizon_seconds=PLANNING_HORIZON_SECONDS,
    )


def build_output_record(sample: Dict[str, Any], generated_result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "datasource": sample["datasource"],
        "id": sample["id"],
        "image": sample["image_paths"],
        "conversations": [
            {"from": "human", "value": sample["user_question"]},
            {
                "from": "gpt",
                "value": generated_result["value"],
            },
        ],
    }


def run_coc_pipeline(
    processor,
    model,
    source_record: Dict[str, Any],
    instructions_context: str,
) -> Dict[str, Any]:
    sample = parse_source_record(source_record)
    logger.info("开始处理样本: %s", sample["id"])

    prompt1 = build_prompt1(sample)
    visual_analysis = infer_qwen_vl(
        processor=processor,
        model=model,
        prompt=prompt1,
        image_paths=sample["image_paths"],
    )

    prompt2 = build_prompt2(sample)
    kinematic_analysis = infer_qwen_vl(
        processor=processor,
        model=model,
        prompt=prompt2,
        image_paths=None,
    )

    prompt3 = build_prompt3(sample, visual_analysis, kinematic_analysis, instructions_context)
    planning_response = infer_qwen_vl(
        processor=processor,
        model=model,
        prompt=prompt3,
        image_paths=None,
        max_new_tokens=MAX_COC_TOKENS,
    )

    generated_result = parse_generated_planning_result(planning_response, sample)
    save_annotated_images(sample, generated_result["coc"], generated_result["trajectory_points"])
    logger.info("样本 %s 生成规划结果: %s", sample["id"], generated_result["value"])
    return build_output_record(sample, generated_result)


def save_results(records: List[Dict[str, Any]], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if output_path.endswith(".jsonl"):
        with open(output_path, "w", encoding="utf-8") as file_obj:
            for record in records:
                file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
    else:
        with open(output_path, "w", encoding="utf-8") as file_obj:
            json.dump(records, file_obj, ensure_ascii=False, indent=2)
    logger.info("结果已保存到: %s", output_path)


if __name__ == "__main__":
    source_records = load_jsonl_records(DATA_PATH, max_samples=MAX_SAMPLES)
    instructions_context = build_instructions_context(INSTRUCTIONS)
    processor, model = load_model_and_processor(MODEL_PATH)

    results: List[Dict[str, Any]] = []
    for record in source_records:
        try:
            results.append(run_coc_pipeline(processor, model, record, instructions_context))
        except Exception as error:
            logger.exception("样本 %s 处理失败: %s", record.get("id"), error)
            results.append(
                {
                    "datasource": record.get("datasource"),
                    "id": record.get("id"),
                    "image": normalize_image_paths(record.get("image")),
                    "error": str(error),
                }
            )

    save_results(results, OUTPUT_PATH)
    print(f"最终结果已写入: {OUTPUT_PATH}")