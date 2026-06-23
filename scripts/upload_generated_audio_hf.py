#!/usr/bin/env python3
"""
上传 LRS2 生成的代理音频到 Hugging Face Dataset（大文件夹模式）。

用法:
    export https_proxy=http://127.0.0.1:7890
    export http_proxy=http://127.0.0.1:7890
    nohup /path/to/python scripts/upload_generated_audio_hf.py > logs_lrs2/upload_hf.out 2>&1 &
"""

import os, sys
from huggingface_hub import HfApi, create_repo

FOLDER = "/4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio"
REPO = "asim0v42/somedataset-2-lipv"

print(f"创建/确认 repo: {REPO}")
create_repo(repo_id=REPO, repo_type="dataset", exist_ok=True)

print(f"上传 {FOLDER} -> {REPO} (large folder mode, 83K files)")
api = HfApi()
api.upload_large_folder(folder_path=FOLDER, repo_id=REPO, repo_type="dataset")
print("完成!")
