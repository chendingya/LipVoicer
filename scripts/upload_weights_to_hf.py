#!/usr/bin/env python3
"""
上传 Lip-reading 权重到 Hugging Face，保持原始目录结构。

用法:
    pip install huggingface_hub
    python scripts/upload_weights_to_hf.py
"""

import os
import sys
import shutil
import tempfile

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(THIS_DIR)
REPO_ID = "asim0v42/lip"

WEIGHT_ITEMS = [
    "mouthroi_processing/benchmarks/LRS3/models/LRS3_V_WER19.1",
    "mouthroi_processing/benchmarks/LRS3/language_models/lm_en_subword",
]

# 检查文件
for item in WEIGHT_ITEMS:
    if not os.path.exists(os.path.join(BASE_DIR, item)):
        print(f"✗ 缺失: {item}")
        sys.exit(1)
print("✓ 文件已就绪")

# 复制到临时目录
tmp = os.path.join(tempfile.gettempdir(), "lipvoicer_upload")
if os.path.exists(tmp):
    shutil.rmtree(tmp)
os.makedirs(tmp)

for item in WEIGHT_ITEMS:
    src = os.path.join(BASE_DIR, item)
    dst = os.path.join(tmp, item)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(src, dst) if os.path.isdir(src) else shutil.copy2(src, dst)
    print(f"  ✓ {item}")

# README
with open(os.path.join(tmp, "README.md"), "w") as f:
    f.write("""---
tags: [lip-reading, lipvoicer]
---

# LipVoicer — Lip Reading Weights

Lip-reading model and language model used in [LipVoicer](https://github.com/yochaiye/LipVoicer),
adapted from [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages).

| Model | Path |
|-------|------|
| Lip-reading (LRS3_V_WER19.1) | `mouthroi_processing/benchmarks/LRS3/models/LRS3_V_WER19.1/` |
| Lip-reading LM | `mouthroi_processing/benchmarks/LRS3/language_models/lm_en_subword/` |
""")

# 上传
from huggingface_hub import login, upload_folder

login()
upload_folder(folder_path=tmp, repo_id=REPO_ID, repo_type="model")
print(f"\n✓ 完成 https://huggingface.co/{REPO_ID}")
shutil.rmtree(tmp)
