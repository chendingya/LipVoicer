#!/usr/bin/env python3
"""
上传 LipVoicer 所有权重到 Hugging Face，保持原始目录结构。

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
    "exp/LRS2/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl",
    "exp/LRS3/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl",
    "ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs2.ckpt",
    "ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs3.ckpt",
    "ASR/callbacks/LRS23/LM/GPT-Small/checkpoints_epoch_10_step_2860.ckpt",
    "ASR/media/tokenizerbpe256.model",
    "ASR/media/tokenizerbpe1024.model",
    "ASR/media/6gram_lrs23.arpa",
    "hifi_gan/g_02400000",
]

for item in WEIGHT_ITEMS:
    if not os.path.exists(os.path.join(BASE_DIR, item)):
        print(f"✗ 缺失: {item}")
        sys.exit(1)
print("✓ 文件已就绪")

tmp = os.path.join(tempfile.gettempdir(), "lipvoicer_upload")
if os.path.exists(tmp):
    shutil.rmtree(tmp)
os.makedirs(tmp)

for item in WEIGHT_ITEMS:
    src = os.path.join(BASE_DIR, item)
    dst = os.path.join(tmp, item)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  ✓ {item}")

from huggingface_hub import login, upload_folder
login()
upload_folder(folder_path=tmp, repo_id=REPO_ID, repo_type="model")
print(f"\n✓ 完成 https://huggingface.co/{REPO_ID}")
shutil.rmtree(tmp)
