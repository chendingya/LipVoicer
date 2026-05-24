# LRS2 批量推理指南

基于 `scripts/batch_infer_pretrain.py`（原 LRS3 推理脚本），LRS2 推理复用同一脚本，仅通过新增参数切换模式。

## 改动概要

| 项目 | LRS3（原有） | LRS2（新增） |
|------|-------------|-------------|
| 文本来源 | `--lipread-text-dir` 目录逐文件 `.txt` | `--tsv-file` + `--wrd-file` 按行对齐 |
| ASR 模型 | 自动加载 LRS3 checkpoint | 自动加载 LRS2 checkpoint |
| 视频列表 | `os.walk()` 遍历目录 | TSV 文件第一列（保持顺序，与 WRD 对齐） |
| 数据集检测 | `--dataset LRS3` 或 auto | `--dataset LRS2` 或 auto（路径含 `lrs2` 自动识别） |

> **`sampling()`、`load_video_frames()`、`run_one_sample()` 等核心推理逻辑完全不动**，只在数据入口做了兼容。

---

## 环境准备

```bash
conda activate lip
cd /4T/home/test/zxy2025/cdy/LipVoicer
```

确认 LRS2 ASR checkpoint 存在：
```bash
ls ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs2.ckpt
```

---

## 单卡快速测试（建议先跑通再全量）

```bash
# 只跑 test 集前几个视频
CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 2
```

跑通后用 `Ctrl+C` 停止，然后开始全量。

---

## 多卡启动

### 2 卡（当前环境）

```bash
bash scripts/launch_lrs2.sh
```

脚本做的事：
1. train（81K 视频）→ 2 卡分片，每卡 1 个 shard
2. 等 train 跑完 → 卡 0 跑 valid（1K），卡 1 跑 test（1K）

### 4 卡

```bash
# train: 4 卡分片
for GPU in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$GPU nohup python scripts/batch_infer_pretrain.py \
        --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
        --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/train \
        --tsv-file lrs2_dataset/train_gen.tsv \
        --wrd-file lrs2_dataset/train_gen.wrd \
        --num-shards 4 --shard-id $GPU \
        --gpu-id 0 --workers 4 \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test 各用一卡
CUDA_VISIBLE_DEVICES=2 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers 4 \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 4 \
    > logs_lrs2/test.out 2>&1 &
wait
```

### 8 卡

```bash
# train: 8 卡分片
for GPU in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$GPU nohup python scripts/batch_infer_pretrain.py \
        --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
        --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/train \
        --tsv-file lrs2_dataset/train_gen.tsv \
        --wrd-file lrs2_dataset/train_gen.wrd \
        --num-shards 8 --shard-id $GPU \
        --gpu-id 0 --workers 4 \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test
CUDA_VISIBLE_DEVICES=6 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers 4 \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 4 \
    > logs_lrs2/test.out 2>&1 &
wait
```

### 通用公式（N 卡）

只需修改两处：
1. `--num-shards N`（分片数 = GPU 数）
2. `--shard-id $GPU`（循环 0 到 N-1）

---

## 参数说明

| 参数 | LRS3 | LRS2 | 说明 |
|------|------|------|------|
| `--src-root` | 视频目录 | 视频目录（用于 relpath 计算） | 必填 |
| `--dst-root` | 输出目录 | 输出目录（建议加 subset 子目录） | 必填 |
| `--lipread-text-dir` | **必填** | 不填 | LRS3 逐文件 .txt |
| `--tsv-file` | 不填 | **必填** | LRS2 视频列表 |
| `--wrd-file` | 不填 | **必填** | LRS2 真值文本 |
| `--dataset` | auto | auto | 默认自动检测，可显式指定 `LRS2`/`LRS3` |
| `--num-shards` | N | N | 总 GPU 数 |
| `--shard-id` | 0~N-1 | 0~N-1 | 当前 GPU 索引 |
| `--workers` | 4 | 4 | 每卡并行 worker 数 |
| `--gpu-id` | 0 | 0 | 在 `CUDA_VISIBLE_DEVICES` 内的索引（通常为 0） |

---

## 输出结构

```
{dst-root}/
├── train/
│   └── main/
│       └── 6330311066473698535/
│           ├── 00011.wav
│           └── 00018.wav
├── valid/
│   └── ...
├── test/
│   └── ...
└── .staging_*/   （临时目录，自动清理）
```

---

## 监控与调试

```bash
# 实时日志
tail -f logs_lrs2/train_shard0.out

# 查看进度（每个分片处理了多少）
grep "ok=" logs_lrs2/train_shard0.out | tail -1

# 停止所有推理进程
pkill -f "batch_infer_pretrain.py"

# 查看失败日志
ls lrs2_generated_audio/../pretrain_generate_log/
```

---

## 常见问题

**Q: 为什么 `--gpu-id` 总是 0？**  
A: 因为外面已经用了 `CUDA_VISIBLE_DEVICES=N` 隔离 GPU，脚本内看到的只有一张卡，所以 `--gpu-id 0`。

**Q: train 跑太慢，能 test/valid 先跑吗？**  
A: 可以。test 和 valid 各自只有 ~1K 视频，单卡几分钟就跑完。直接执行：
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_pretrain.py \
    --src-root ... --dst-root .../test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 4
```

**Q: 断点续传怎么办？**  
A: 脚本会自动跳过已存在的 `.wav` 文件（`_has_existing_audio`），重新运行同一命令即可。也可以用 `--skip-list` 手动指定跳过清单。
