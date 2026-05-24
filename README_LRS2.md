# LRS2 批量推理指南

复用 `scripts/batch_infer_pretrain.py`，通过新增 `--tsv-file` / `--wrd-file` 参数支持 LRS2。

**已验证**：test 集 18/18 成功，0 失败，单视频 ~55-65s（RTX 3090）。

---

## 文件准备：`lrs2_dataset/` 放哪里

将 LRS2 的 TSV + WRD 文件放在项目根目录下的 `lrs2_dataset/`，结构如下：

```
LipVoicer/
├── lrs2_dataset/
│   ├── train_gen.tsv      # 81,122 行（+1 行 header）
│   ├── train_gen.wrd      # 81,122 行
│   ├── valid_gen.tsv      # 1,082 行
│   ├── valid_gen.wrd      # 1,082 行
│   ├── test_gen.tsv       # 1,243 行
│   └── test_gen.wrd       # 1,243 行
├── scripts/
│   ├── batch_infer_pretrain.py
│   └── launch_lrs2.sh
└── ...
```

TSV 格式（首行是 src-root，后续每行 tab 分隔）：

```
/4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s
lrs2_video_seg16s/main	/.../main/6330311066473698535/00011.mp4	/.../00011.wav	62	39680	2.42
```

WRD 格式（每行一句真值文本，与 TSV 行序一一对应）。

> **TSV 和 WRD 行数必须相等**。脚本会按顺序将第 i 条 WRD 文本分配给第 i 个 TSV 视频。

---

## 参数说明

| 参数 | 必填 | 默认值 | 说明 |
|------|:---:|--------|------|
| `--src-root` | ✅ | - | 视频根目录，用于计算 relpath 构建输出路径。LRS2 即为 `lrs2_video_seg16s/main` 的目录 |
| `--dst-root` | ✅ | - | 生成 WAV 的输出根目录。建议按子集分开，如 `.../lrs2_generated_audio/train` |
| `--tsv-file` | ✅ | - | TSV 文件路径。提供视频有序列表，与 WRD 按行对齐 |
| `--wrd-file` | ✅ | - | WRD 文件路径。每行一句 ground truth 文本，作为 ASR 梯度引导 |
| `--num-shards` | | 1 | 总 GPU 数（分片数）。每卡一个 shard，互不重复 |
| `--shard-id` | | 0 | 当前 GPU 的分片编号，取值 `0 ~ (num-shards - 1)` |
| `--num-sub-shards` | | 1 | 子分片数。单卡内进一步拆分，适合显存不足以跑全部视频时 |
| `--sub-shard-id` | | 0 | 子分片编号 |
| `--gpu-id` | | 0 | 在 `CUDA_VISIBLE_DEVICES` 中的索引。因为外部已用 CUDA_VISIBLE_DEVICES 隔离，此处填 `0` |
| `--workers` | | 1 | 每卡并行 Worker 数（详见下方显存说明） |
| `--dataset` | | auto | `auto` 从 src-root 路径自动检测，或显式指定 `LRS2`/`LRS3` |
| `--w-video` | | 2.0 | 视频引导权重 w1 |
| `--w-asr` | | 1.5 | ASR 引导权重 w2 |
| `--asr-start` | | 270 | ASR 引导开始步数（DDPM 反向扩散共 400 步） |
| `--skip-list` | | - | 已完成视频的跳过清单（每行一个路径），支持断点续传 |
| `--config-name` | | config | Hydra 配置文件名 |
| `--ckpt-path` | | 从 config 读取 | MelGen 模型 checkpoint 路径 |
| `--save-intermediates` | | 否 | 是否保存 mel-spectrogram 中间结果 |

### `--num-shards` / `--shard-id` 的作用

分片使用 MD5(path) 哈希，同一视频始终落到同一 shard，多机多卡互不冲突。例如 8 卡分 train（81K 视频）：

```
CUDA_VISIBLE_DEVICES=0 ... --num-shards 8 --shard-id 0 --workers 4   # 卡0，~10K 视频
CUDA_VISIBLE_DEVICES=7 ... --num-shards 8 --shard-id 7 --workers 4   # 卡7，~10K 视频
```

### `--workers` 与显存的关系

每个 Worker 加载完整模型（MelGen 57M + ASR 34M + Vocoder 14M ≈ 105M 参数）。实测单 worker 峰值显存（含 400 步扩散 + ASR 梯度反传）：

| 阶段 | 显存 |
|------|------|
| 模型加载 | ~1.7 GB |
| 推理峰值 | ~3.0 GB |

多 worker 共享 GPU 时显存近似线性叠加：

| GPU 显存 | 安全 Worker 数 | 实际峰值（估算） |
|----------|:------------:|------|
| 24 GB（RTX 3090/4090） | 4 ~ 6 | 12 ~ 18 GB |
| 48 GB（A6000 等） | 8 ~ 12 | |
| 80 GB（A100 / H100） | 12 ~ 20 | 留 > 20% 余量给 OS + CUDA 上下文 |

> 建议 80GB 卡用 **8 ~ 12 个 worker**，兼顾吞吐和稳定性。如果出现 OOM，降低 worker 数即可。

---

## 多卡推理

### 通用 N 卡命令

```bash
# train（视频最多，建议全卡分片）
for GPU in $(seq 0 $((N-1))); do
    CUDA_VISIBLE_DEVICES=$GPU nohup python scripts/batch_infer_pretrain.py \
        --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
        --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/train \
        --tsv-file lrs2_dataset/train_gen.tsv \
        --wrd-file lrs2_dataset/train_gen.wrd \
        --num-shards N --shard-id $GPU \
        --gpu-id 0 --workers W \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test（小数据集，各一张卡跑）
CUDA_VISIBLE_DEVICES=$((N-2)) nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers W \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=$((N-1)) nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/../lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers W \
    > logs_lrs2/test.out 2>&1 &
wait
```

- 替换 `N` 为 GPU 数量，`W` 为每卡 Worker 数
- `logs_lrs2/` 需提前创建：`mkdir -p logs_lrs2`

### 8 卡示例（80G 显存，worker=8）

```bash
mkdir -p logs_lrs2

# train: 8 卡 × 8 workers，每卡 ~10K 视频
for GPU in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$GPU nohup python scripts/batch_infer_pretrain.py \
        --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
        --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/train \
        --tsv-file lrs2_dataset/train_gen.tsv \
        --wrd-file lrs2_dataset/train_gen.wrd \
        --num-shards 8 --shard-id $GPU \
        --gpu-id 0 --workers 8 \
        > logs_lrs2/train_shard${GPU}.out 2>&1 &
done
wait

# valid + test
CUDA_VISIBLE_DEVICES=6 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/valid \
    --tsv-file lrs2_dataset/valid_gen.tsv \
    --wrd-file lrs2_dataset/valid_gen.wrd \
    --gpu-id 0 --workers 8 \
    > logs_lrs2/valid.out 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/test \
    --tsv-file lrs2_dataset/test_gen.tsv \
    --wrd-file lrs2_dataset/test_gen.wrd \
    --gpu-id 0 --workers 8 \
    > logs_lrs2/test.out 2>&1 &
wait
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

---

## 输出结构

```
{dst-root}/
├── train/
│   └── main/6330311066473698535/
│       ├── 00011.wav
│       └── 00018.wav
├── valid/...
└── test/...
```

输出路径与原视频路径结构一致，一一对应。

---

## 环境要求

```bash
conda activate lip
cd /4T/home/test/zxy2025/cdy/LipVoicer
# 确认 checkpoint 存在
ls ASR/callbacks/LRS23/AO/EffConfCTC/checkpoints_ft_lrs2.ckpt
ls exp/LRS3/wnet_h512_d12_T400_betaT0.02/checkpoint/1000000.pkl
ls hifi_gan/g_02400000
```

---

## 监控

```bash
tail -f logs_lrs2/train_shard0.out              # 实时日志
grep "ok=" logs_lrs2/train_shard0.out | tail -1 # 进度
watch -n 1 nvidia-smi                            # 显存
pkill -f "batch_infer_pretrain.py"              # 停止
```

## 断点续传

脚本内置断点续传：每次处理前检查目标路径是否已存在 `.wav` 文件，存在则自动跳过。中断后**重新运行同一命令**即可继续，不会重复处理已完成视频。

```bash
# 被手动 pkill 或意外中断后，直接重跑：
CUDA_VISIBLE_DEVICES=0 nohup python scripts/batch_infer_pretrain.py \
    --src-root ... --dst-root ... --tsv-file ... --wrd-file ... \
    --num-shards 8 --shard-id 0 --gpu-id 0 --workers 8 \
    > logs_lrs2/train_shard0.out 2>&1 &
```

也可用 `--skip-list` 显式指定跳过清单。
