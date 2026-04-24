import re

# 假设你从 JSONL 中读取了一条记录
def parse_human_info(human_text: str) -> dict:
    """从 human 消息中提取导航指令、位置、速度、加速度"""
    result = {
        "navigation": "",
        "position": "",
        "velocity": "",
        "acceleration": ""
    }
    nav_match = re.search(r"The navigation information is:\s*(\w+)", human_text)
    if nav_match:
        result["navigation"] = nav_match.group(1)
    pos_match = re.search(r"The current position is\s*\(([-\d\.]+),([-\d\.]+)\)", human_text)
    if pos_match:
        result["position"] = f"({pos_match.group(1)},{pos_match.group(2)})"
    vel_match = re.search(r"Current velocity is:\s*\(([-\d\.]+),([-\d\.]+)\)", human_text)
    if vel_match:
        result["velocity"] = f"({vel_match.group(1)},{vel_match.group(2)})"
    acc_match = re.search(r"current accelerate is:\s*\(([-\d\.]+),([-\d\.]+)\)", human_text)
    if acc_match:
        result["acceleration"] = f"({acc_match.group(1)},{acc_match.group(2)})"
    return result

# 之后才能调用
info = parse_human_info(human_text)

record = {
    "conversations": [
        {
            "from": "human",
            "value": "Here is front views of a driving vehicle:\n<image>\nThe navigation information is: straight\nThe current position is (0.00,0.00)\nCurrent velocity is: (0.00,-0.00) and current accelerate is: (0.03,0.00)\nPredict the optimal driving action for the next 4 seconds with 8 new waypoints.\nHow will the ego vehicle drive next?"
        }
    ]
}

human_text = record["conversations"][0]["value"]
info = parse_human_info(human_text)

# 然后可以用于 Prompt 的替换
prompt_template = "Navigation: {nav}, Position: {pos}, Velocity: {vel}, Acceleration: {acc}"
filled_prompt = prompt_template.format(
    nav=info["navigation"],
    pos=info["position"],
    vel=info["velocity"],
    acc=info["acceleration"]
)
print(filled_prompt)
# 输出: Navigation: straight, Position: (0.00,0.00), Velocity: (0.00,-0.00), Acceleration: (0.03,0.00)