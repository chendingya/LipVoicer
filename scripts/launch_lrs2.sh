#!/bin/bash
# ============================================================
# LRS2 批量推理启动脚本（适配 N 卡，当前环境 2 卡）
#
# 用法:
#   conda activate lip
#   cd /4T/home/test/zxy2025/cdy/LipVoicer
#   bash scripts/launch_lrs2.sh
#
# 停止:  pkill -f "batch_infer_pretrain.py"
# 监控:  tail -f logs_lrs2/train_shard0.out
# ============================================================

set -e
cd /4T/home/test/zxy2025/cdy/LipVoicer

# ==================== 用户配置区 ====================
# 修改这里的路径适配你的环境
LRS2_DATASET_DIR="./lrs2_dataset"
DST_ROOT="/4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio"
SRC_ROOT="/4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main"
LOG_DIR="./logs_lrs2"
WORKERS=6           # 每张卡并行 worker 数（24G 可用 6~8，80G 可用 12~16）
# =====================================================

mkdir -p "$LOG_DIR"

# ---------- Step 1: train 分片推理 ----------
echo "======== 启动 Train set 推理 ========"
# 当前环境 2 卡，num-shards 设为 2
# 更多卡时只需改 NUM_GPUS，参考 README_LRS2.md
NUM_GPUS=2

for ((GPU=0; GPU<NUM_GPUS; GPU++)); do
    LOG="$LOG_DIR/train_shard${GPU}.out"
    echo "  卡 $GPU → shard $GPU/$NUM_GPUS, 日志: $LOG"
    CUDA_VISIBLE_DEVICES=$GPU nohup python scripts/batch_infer_pretrain.py \
        --src-root "$SRC_ROOT" \
        --dst-root "${DST_ROOT}/train" \
        --tsv-file "${LRS2_DATASET_DIR}/train_gen.tsv" \
        --wrd-file "${LRS2_DATASET_DIR}/train_gen.wrd" \
        --num-shards $NUM_GPUS --shard-id $GPU \
        --gpu-id 0 --workers $WORKERS \
        > "$LOG" 2>&1 &
done
echo "Train 分片已启动，等待完成..."
wait
echo "Train set 推理完成！"

# ---------- Step 2: valid + test（小数据集不拆分）----------
echo ""
echo "======== 启动 Valid + Test ========"

CUDA_VISIBLE_DEVICES=0 nohup python scripts/batch_infer_pretrain.py \
    --src-root "$SRC_ROOT" \
    --dst-root "${DST_ROOT}/valid" \
    --tsv-file "${LRS2_DATASET_DIR}/valid_gen.tsv" \
    --wrd-file "${LRS2_DATASET_DIR}/valid_gen.wrd" \
    --gpu-id 0 --workers $WORKERS \
    > "$LOG_DIR/valid.out" 2>&1 &

CUDA_VISIBLE_DEVICES=1 nohup python scripts/batch_infer_pretrain.py \
    --src-root "$SRC_ROOT" \
    --dst-root "${DST_ROOT}/test" \
    --tsv-file "${LRS2_DATASET_DIR}/test_gen.tsv" \
    --wrd-file "${LRS2_DATASET_DIR}/test_gen.wrd" \
    --gpu-id 0 --workers $WORKERS \
    > "$LOG_DIR/test.out" 2>&1 &

echo "Valid + Test 已启动（卡 0、卡 1）"
wait

echo ""
echo "=========================================="
echo "  全部完成！输出: $DST_ROOT"
echo "=========================================="
