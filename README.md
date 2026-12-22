# AI 实习项目与 GitHub 开源复现工作区 (D:\Projects\ai_lab)

与毕设工作区 (`D:\graduate_essay`) 独立隔离，专用于 2027 年 4 月实习项目开发与 GitHub 开源项目复现。

## 目录规范
- `01_qwen_vl_posttrain/` : 简历项目 2（Qwen2.5-VL-3B 4-bit QLoRA SFT -> 轻量 GRPO/DPO -> 量化部署压测）
- `02_github_repro/`      : GitHub 开源仓库克隆与二次开发（如 `LLaMA-Factory`、`sam2`、`llama.cpp`）
- `datasets/`             : 公共微调与评测数据集（ChartQA / DocVQA / Grounding 等，统一存放不散落）
- `notes/`                : 复现踩坑记录、消融实验表与面试追问笔记

## 统一 Python / GPU 环境
已在 `.vscode/settings.json` 自动绑定 Conda 主力环境 `dl` (`D:\conda-envs\dl\python.exe`)：
- Python 3.11.18 + PyTorch 2.7.1+cu118 (RTX 4070 8GB)
- 模型缓存统一走 `D:\hf_cache`（镜像 `https://hf-mirror.com`）

终端手动激活：
```powershell
conda activate dl
```
