def parse_box(text):
    left = text.find("[")
    right = text.find("]")

    if left == -1 or right == -1 or right <= left:
        return None

    inside = text[left + 1 : right]

    parts = inside.split(",")
    if len(parts) != 4:
        return None

    try:
        box = [int(p.strip()) for p in parts]
    except ValueError:
        return None

    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box

replies = [
    "目标在画面中央，坐标为 [110, 100, 270, 260]。",
    "大概在屏幕左下角的位置吧",
    "框坐标是 [200, 200, 100, 100]", 
]

for i, reply in enumerate(replies, start=1):
    result = parse_box(reply)
    print(f"回复 {i} -> 解析结果: {result}")