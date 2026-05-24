# LRS2 批量推理指南

基于 `scripts/batch_infer_pretrain.py`（原 LRS3 推理脚本），LRS2 推理复用同一脚本，仅通过新增参数切换模式。

## 改动概要

| 项目 | LRS3（原有） | LRS2（新增） |
|------|-------------|-------------|
| 文本来源 | `--lipread-text-dir` 目录逐文件 `.txt`（WRD 真值） | `--tsv-file` + `--wrd-file` 按行对齐（WRD 真值） |
| ASR 模型 | 自动加载 LRS3 checkpoint | 自动加载 LRS2 checkpoint |
| 视频列表 | `os.walk()` 遍历目录 | TSV 文件第二列（保持顺序，与 WRD 对齐） |
| 数据集检测 | auto / `--dataset LRS3` | auto（路径含 `lrs2` 自动识别）/ `--dataset LRS2` |
| 文本传递方式 | 逐文件读取 `.txt` | 从 WRD 构建 dict，随 task 参数逐条传入（避免 spawn 多进程共享内存问题） |

> **`sampling()`、`load_video_frames()` 等核心推理逻辑完全不动**，只在数据入口做了兼容。

---

## 验证结果

- 测试集（test，1243 视频）双卡各取分片实测，18/18 成功，0 失败
- 单视频耗时约 **55-65 秒**（RTX 3090）
- 输出路径与原视频路径结构一致，一一对应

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

## 单卡快速测试

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 1
```

> **注意：`--workers 1`**。多 worker 模式下 `mp.Pool` 使用 `spawn` 启动，文本参数传递存在兼容性问题。多卡并行应通过 `--num-shards` 分片，每卡一个进程，而非在单卡上开多个 worker。

---

## 多卡启动

### 2 卡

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
        --gpu-id 0 --workers 1 \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test 各用一卡
CUDA_VISIBLE_DEVICES=2 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers 1 \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=3 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 1 \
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
        --gpu-id 0 --workers 1 \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test
CUDA_VISIBLE_DEVICES=6 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers 1 \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 1 \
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
| `--dst-root` | 输出目录 | 输出目录（建议带 subset 子目录） | 必填 |
| `--lipread-text-dir` | **必填** | 不填 | LRS3 逐文件 .txt |
| `--tsv-file` | 不填 | **必填** | LRS2 视频列表 |
| `--wrd-file` | 不填 | **必填** | LRS2 真值文本（每行一个，按序对应 TSV） |
| `--dataset` | auto | auto | 默认自动检测，可显式指定 `LRS2`/`LRS3` |
| `--num-shards` | N | N | 总 GPU 数 |
| `--shard-id` | 0~N-1 | 0~N-1 | 当前 GPU 索引 |
| `--workers` | 4 | **1** | 每卡进程数（LRS2 当前建议 1） |
| `--gpu-id` | 0 | 0 | `CUDA_VISIBLE_DEVICES` 内的索引（通常 0） |
| `--w-video` | 2.0 | 2.0 | 视频引导权重 |
| `--w-asr` | 1.5 | 1.5 | ASR 引导权重 |
| `--asr-start` | 270 | 270 | ASR 引导开始步数 |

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

# 查看进度
grep "ok=" logs_lrs2/train_shard0.out | tail -1

# 停止所有推理进程
pkill -f "batch_infer_pretrain.py"

# 查看失败日志
ls ../lrs2_generated_audio/pretrain_generate_log/
```

---

## 需要修改的路径

以下为用户需按自身环境修改的路径，在 `scripts/launch_lrs2.sh` 和手动命令中替换：

| 变量 | 说明 | 示例值 |
|------|------|--------|
| `--src-root` | LRS2 视频目录 | `/.../lrs2_video_seg16s/main` |
| `--dst-root` | 生成音频输出目录 | `/.../lrs2_generated_audio/{subset}` |
| `--tsv-file` | TSV 文件 | `lrs2_dataset/{subset}_gen.tsv` |
| `--wrd-file` | WRD 文件 | `lrs2_dataset/{subset}_gen.wrd` |

---

## 常见问题

**Q: 为什么 `--gpu-id` 总是 0？**  
A: 外面用 `CUDA_VISIBLE_DEVICES=N` 隔离 GPU，脚本内只看到一张卡。

**Q: 为什么 `--workers` 只能设为 1？**  
A: 多 worker 使用 `mp.Pool(spawn)`，WRD 文本通过 task 参数逐条传递时存在序列化兼容问题。多卡并行通过 `--num-shards` 分片实现，每卡一个进程，效果相同。

**Q: 能用子分片 (`--num-sub-shards`) 吗？**  
A: 可以，与 LRS3 完全一致。适合单卡内进一步拆分大量视频。

**Q: 断点续传怎么办？**  
A: 脚本自动跳过已存在的 `.wav`，重新运行同一命令即可。也可用 `--skip-list`。

**Q: train 跑太慢，能 test/valid 先跑吗？**  
A: test/valid 各 ~1K 视频，单卡约 15-18 小时。可直接执行：
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/batch_infer_pretrain.py \
    --src-root ... --dst-root .../test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 1
```

**Q: 数据集规模？**  
A: train 81,122 / valid 1,082 / test 1,243，总计 ~83K 视频。单卡 ~55-65s/video。

**Q: 文本来源是 ground truth 还是唇读预测？**  
A: `.wrd` 文件是 ground truth 真值文本（与 LRS3 的 `--lipread-text-dir` 对应 `.txt` 一致，都是 WRD 真值）。
