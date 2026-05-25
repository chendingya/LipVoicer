#!/usr/bin/env python3
"""
将 LipVoicer 所有权重文件上传到 Hugging Face，保持原始目录结构。

需要安装: pip install huggingface_hub

用法:
    python scripts/upload_weights_to_hf.py

目录结构（上传到 HF 后的结构）:
    exp/
    ├── LRS2/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl (654M)
    └── LRS3/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl (654M)
    ASR/
    ├── callbacks/LRS23/AO/EffConfCTC/
    │   ├── checkpoints_ft_lrs2.ckpt (392M)
    │   └── checkpoints_ft_lrs3.ckpt (392M)
    ├── callbacks/LRS23/LM/GPT-Small/
    │   └── checkpoints_epoch_10_step_2860.ckpt (331M)
    └── media/
        ├── tokenizerbpe256.model (236K)
        ├── tokenizerbpe1024.model (248K)
        └── 6gram_lrs23.arpa (162M)
    hifi_gan/
    └── g_02400000 (54M)
    mouthroi_processing/
    └── benchmarks/LRS3/
        ├── models/LRS3_V_WER19.1/  (956M)
        └── language_models/lm_en_subword/ (206M)
"""

import os
import sys
import shutil
import tempfile

# 添加项目根目录到路径
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LIPVOICER_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, LIPVOICER_DIR)

# ============================================================
# 需要上传的权重文件/目录列表（相对于 LipVoicer 根目录）
# ============================================================
WEIGHT_ITEMS = [
    # MelGen checkpoints
    "exp/LRS2/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl",
    "exp/LRS3/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl",

    # ASR finetuned checkpoints (LRS2 + LRS3)
    "ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs2.ckpt",
    "ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs3.ckpt",

    # Language model for ASR beam search
    "ASR/callbacks/LRS23/LM/GPT-Small/checkpoints_epoch_10_step_2860.ckpt",

    # Tokenizer models
    "ASR/media/tokenizerbpe256.model",
    "ASR/media/tokenizerbpe1024.model",

    # 6-gram language model (for ASR decoder)
    "ASR/media/6gram_lrs23.arpa",

    # HiFi-GAN vocoder
    "hifi_gan/g_02400000",

    # Lip-reading model (Visual Speech Recognition)
    "mouthroi_processing/benchmarks/LRS3/models/LRS3_V_WER19.1",

    # Lip-reading language model
    "mouthroi_processing/benchmarks/LRS3/language_models/lm_en_subword",
]

# Hugging Face 仓库配置（修改为你自己的）
HF_REPO_ID = "asim0v42/lip"

# 上传前需要确认：是否使用 git-lfs 追踪大文件
# HF 自动对大文件使用 LFS，无需额外配置


def check_files_exist(base_dir, items):
    """检查所有权重文件是否存在"""
    missing = []
    for item in items:
        path = os.path.join(base_dir, item)
        if not os.path.exists(path):
            missing.append(item)
    if missing:
        print("以下文件/目录不存在，请先运行 download_checkpoints.py：")
        for m in missing:
            print(f"  ✗ {m}")
        sys.exit(1)
    print("✓ 所有权重文件已就绪")


def prepare_upload_dir(base_dir, items, upload_dir):
    """将权重文件按目录结构复制到上传临时目录"""
    print("准备上传目录...")
    for item in items:
        src = os.path.join(base_dir, item)
        dst = os.path.join(upload_dir, item)
        os.makedirs(os.path.dirname(dst), exist_ok=True)

        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    print(f"✓ 复制完成 -> {upload_dir}")

    # 写一个 README
    readme_path = os.path.join(upload_dir, "README.md")
    with open(readme_path, "w") as f:
        f.write("""---
tags:
- lip-reading
- speech-generation
- diffusion
- asr
- lipvoicer
---

# LipVoicer Pretrained Weights

Pretrained checkpoints for [LipVoicer](https://github.com/yochaiye/LipVoicer).

## Included Models

| Model | Size | Path |
|-------|------|------|
| MelGen LRS2 | 654 MB | `exp/LRS2/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl` |
| MelGen LRS3 | 654 MB | `exp/LRS3/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl` |
| ASR FT LRS2 | 392 MB | `ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs2.ckpt` |
| ASR FT LRS3 | 392 MB | `ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs3.ckpt` |
| Transformer LM | 331 MB | `ASR/callbacks/LRS23/LM/GPT-Small/checkpoints_epoch_10_step_2860.ckpt` |
| BPE Tokenizer | 236 KB | `ASR/media/tokenizerbpe256.model` |
| BPE Tokenizer LM | 248 KB | `ASR/media/tokenizerbpe1024.model` |
| 6-gram LM | 162 MB | `ASR/media/6gram_lrs23.arpa` |
| HiFi-GAN | 54 MB | `hifi_gan/g_02400000` |
| Lip-Reading Model | 956 MB | `mouthroi_processing/benchmarks/LRS3/models/LRS3_V_WER19.1/` |
| Lip-Reading LM | 206 MB | `mouthroi_processing/benchmarks/LRS3/language_models/lm_en_subword/` |

## Usage

Clone LipVoicer and place these files into the corresponding directories.
""")

    print("✓ README.md 已生成")


def upload():
    """上传到 Hugging Face"""
    base_dir = LIPVOICER_DIR

    # 1. 检查文件
    check_files_exist(base_dir, WEIGHT_ITEMS)

    # 2. 复制到临时目录
    upload_root = os.path.join(tempfile.gettempdir(), "lipvoicer_weights_upload")
    if os.path.exists(upload_root):
        shutil.rmtree(upload_root)
    os.makedirs(upload_root, exist_ok=True)

    prepare_upload_dir(base_dir, WEIGHT_ITEMS, upload_root)

    # 3. 上传
    print(f"\n开始上传到 Hugging Face: {HF_REPO_ID} ...")
    print(f"(总大小约 4.7 GB，请确保网络稳定)")

    try:
        from huggingface_hub import login, upload_folder
    except ImportError:
        print("请先安装 huggingface_hub: pip install huggingface_hub")
        sys.exit(1)

    # 登录 (如需 token 可从环境变量 HF_TOKEN 读取)
    login()

    upload_folder(
        folder_path=upload_root,
        repo_id=HF_REPO_ID,
        repo_type="model",
    )

    print(f"\n✓ 上传完成！https://huggingface.co/{HF_REPO_ID}")

    # 4. 清理
    shutil.rmtree(upload_root)
    print("✓ 临时目录已清理")


if __name__ == "__main__":
    upload()
