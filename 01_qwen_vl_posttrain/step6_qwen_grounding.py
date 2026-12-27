import torch
import cv2
import time
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

'''函数工具区'''
#iou计算函数
def compute_iou(gt, pred):
    x1 = max(gt[0], pred[0])
    y1 = max(gt[1], pred[1])
    x2 = min(gt[2], pred[2])
    y2 = min(gt[3], pred[3])
    
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
    area_pred = (pred[2] - pred[0]) * (pred[3] - pred[1])
    union = area_pred + area_gt - inter

    if union == 0:
        return 0.0
    return inter / union

#提取回复中的坐标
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
        
    return box

'''提问、模型加载'''

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("1. 正在用 4-bit 量化加载本地 Qwen2.5-VL-3B")
t0 = time.time()

#配置4-bit量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

#加载模型
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    local_files_only=True,
    use_kernels=False,
)

processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
print(f"\t加载完成！耗时{time.time() - t0:.1f}秒")

img = Image.open("01_qwen_vl_posttrain/demo_boxes.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content":[
            {"type": "image", "image":img},
            {"type": "text", "text": "请定位图中红色矩形框的位置，直接输出它的边界框像素坐标，格式为 [x1, y1, x2, y2]。"},
        ]
    }
]

#打包成张量送进显卡
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages) 
inputs = processor(
    text = [text],
    images = image_inputs,
    videos = video_inputs,
    padding = True,
    return_tensors = "pt",
).to("cuda")

print("2. 正在看图思考中...")
t1 = time.time()
with torch.no_grad():
    generated_ids = model.generate(**inputs, max_new_tokens=128)

new_tokens = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

#统计显存峰值
peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
print("\n=== Qwen2.5-VL-3B 的回答 ===")
print(answer)
print("=============================")
print(f"推理耗时：{time.time() - t1:.2f} 秒 | 峰值显存：{peak_vram_gb:.2f}GB")

'''整理答案'''
pred_box = parse_box(answer)
if pred_box is None:
    print("格式解析失败")
    exit()

'''计算iou'''
target_gt = [110, 100, 270, 260]
iou = compute_iou(target_gt, pred_box) 
print(f"iou计算结果为： {iou:.3f}")

'''可视化'''
img2 = cv2.imread("01_qwen_vl_posttrain/demo_boxes.png")
if img2 is None:
    print("图片读取失败，请检查路径")
    exit()
cv2.rectangle(img2, (pred_box[0], pred_box[1]), (pred_box[2], pred_box[3]), (255, 0, 0), 3) 
cv2.imwrite("01_qwen_vl_posttrain/result_grounding.png", img2) 
cv2.imshow("result", img2)  
cv2.waitKey(0)
cv2.destroyAllWindows()
