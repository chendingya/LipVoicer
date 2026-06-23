# LRS2 数据集与生成音频结构说明

## 1. 总体结论

LRS2 数据已预处理完成，生成的音频是基于预处理好的视频文件推理得到的。三部分数据位于同一根目录下：

```
/4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/
├── lrs2_video_seg16s/      # 预处理后的视频片段（.mp4）+ 原始音频（.wav）
├── lrs2_text_seg16s/       # 对应的文本标签（.txt，每行英文）
└── lrs2_generated_audio/   # 我们用 LipVoicer 推理生成的音频
```

从 TSV 文件可明确确认，生成的音频就是拿 `lrs2_video_seg16s/` 中的 `.mp4` 视频跑出来的：

```
# train_gen.tsv 示例
lrs2_video_seg16s/pretrain  <mp4绝对路径>  <wav绝对路径>  93  59520  3.23

# valid_gen.tsv 示例
lrs2_video_seg16s/main  <mp4绝对路径>  <wav绝对路径>  95  60800  2.89
```

---

## 2. 目录结构对应关系

生成音频的外层比原始视频多了一层 split 划分（train/valid/test），内层仍保留 main/pretrain 子目录，看起来不同但一一对应：

```
原始视频                              生成音频
lrs2_video_seg16s/                    lrs2_generated_audio/
├── main/    (含 val + test)          ├── valid/main/<speaker>/     ← 来自 main/
└── pretrain/ (训练集)                ├── test/main/<speaker>/      ← 来自 main/
                                      └── train/pretrain/<speaker>/ ← 来自 pretrain/
```

**说明**：LRS2 原始划分是 `main`（含 validation 和 test）和 `pretrain`（训练集）。生成音频外层套了 `train/valid/test` 三分目录，内层仍保留 `main`/`pretrain` 子目录名，所以两者目录结构看起来不同，但实际上每个文件都能一一对应。

---

## 3. CSV 文件字段说明

文件位置：`labels/lrs2_{train,val,test}_transcript_lengths_seg16s.csv`

格式：**4 列，逗号分隔**

以这条为例：

```
lrs2, lrs2_video_seg16s/main/6300370419826092098/00001.mp4, 95, 4248 4903 3231 5034 4635 2456 4800 2598 3397 3819 479 473 1083
```

| 列 | 值 | 含义 |
|----|-----|------|
| 1 | `lrs2` | 数据集名 |
| 2 | `.../00001.mp4` | 视频相对路径 |
| 3 | `95` | **视频帧数**（25 fps） |
| 4 | `4248 4903 ...` | **BPE token IDs**（AVSR tokenizer 编码后的子词序列） |

### 帧数验证

| 文件 | CSV 列3 | ffprobe 实测帧数 | 时长(秒) |
|------|---------|------------------|----------|
| 00001.mp4 | 95 | 95 | 3.80 |
| 00002.mp4 | 58 | 58 | 2.32 |
| 00003.mp4 | 39 | 39 | 1.56 |

帧数完全对应，`帧数 ÷ 25fps = 时长`。

### 为什么列4 token 数和 txt 单词数对不上

| 文件 | txt 内容 | 单词数 | CSV 列4 token 数 |
|------|----------|--------|------------------|
| 00001 | "SO WE NEED YOU TO HELP US IN OUR REVIVAL CAMPAIGN" | 11 | 13 |
| 00002 | （略） | 12 | 12 |
| 00003 | （略） | 5 | 5 |

**原因**：列4 是 BPE（Byte-Pair Encoding）子词编码后的 token ID 序列，不是单词数。一个单词可能被拆成多个子词 token（例如 `REVIVAL` 可能拆成 2 个 token），所以 token 数 ≥ 单词数，不一定相等。

---

## 4. TSV 文件字段说明（更完整）

文件位置：`/4T/home/test/zxy2025/cdy/LipVoicer/lrs2_dataset/{train,valid,test}_gen.tsv`

格式：**6 列，tab 分隔**（第一行为 root 目录，第二行起为数据）

| 列 | 含义 | 示例 |
|----|------|------|
| 1 | 子目录 | `lrs2_video_seg16s/pretrain` |
| 2 | mp4 绝对路径 | `.../00049_00.mp4` |
| 3 | wav 绝对路径 | `.../00049_00.wav` |
| 4 | **视频帧数** | `93` |
| 5 | **音频采样数** | `59520`（= 帧数/25fps × 16000Hz） |
| 6 | **时长(秒)** | `3.23` |

验证：`93 帧 ÷ 25fps × 16000Hz = 59520 采样` ✓

### 帧数与音频长度获取方式

| 需求 | 看哪个文件 |
|------|-----------|
| 视频帧数 | CSV 列3 **或** TSV 列4 |
| 音频采样数 | TSV 列5 |
| 时长(秒) | TSV 列6（或用 帧数/25 计算） |
| BPE token 序列 | CSV 列4 |
| 原始文本 | `lrs2_text_seg16s/<split>/<speaker>/<id>.txt` |

---

## 5. 数据量统计

| 划分 | 视频来源 | 生成音频目录 | 文件数 |
|------|----------|-------------|--------|
| train | pretrain/ | train/pretrain/ | 81,122 |
| valid | main/ | valid/main/ | 1,082 |
| test | main/ | test/main/ | 1,243 |
| **合计** | | | **83,447** |

生成音频已全部上传至 HuggingFace：`asim0v42/somedataset-2-lipv`（83,447 个 WAV 文件）。
