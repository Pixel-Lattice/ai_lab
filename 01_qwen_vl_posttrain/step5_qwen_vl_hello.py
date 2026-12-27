import time
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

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
            {"type": "text", "text": "请用中文简短描述这张图片里画了什么，并读出图上的文字和数字。"},
        ]
    }
]

#打包成张量送进显卡
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages) # type: ignore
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
    generated_ids = model.generate(**inputs, max_new_tokens=128)# type: ignore

new_tokens = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
answer = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

#统计显存峰值
peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
print("\n=== Qwen2.5-VL-3B 的回答 ===")
print(answer)
print("=============================")
print(f"推理耗时：{time.time() - t1:.2f} 秒 | 峰值显存：{peak_vram_gb:.2f}GB")