#!/bin/bash

# 配置参数
SRC_ROOT="/4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/pretrain"
DST_ROOT="/4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/pretrain_generated_audio_test"
TEXT_DIR="/4T/lipreading_dataset/lrs3_text_video/lrs3_text_seg24s/pretrain"
SKIP_LIST="/4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/skiplist-YZWL.txt"

NUM_SHARDS=8
PROCESSES_PER_GPU=4  # 每张卡4个进程（24G显存，每进程4-5G，留余量）

# 定义每张GPU处理哪些分片（根据需要修改）
# 格式: GPU编号:分片号
declare -A GPU_SHARDS
GPU_SHARDS[0]="4"  # GPU 0 处理分片 4
GPU_SHARDS[1]="5"  # GPU 1 处理分片 5
# GPU_SHARDS[0]="6"  # 下一轮改成这样
# GPU_SHARDS[1]="7"

echo "========================================="
echo "启动配置："
echo "  总分片数: $NUM_SHARDS"
echo "  每GPU进程数: $PROCESSES_PER_GPU"

for gpu_id in "${!GPU_SHARDS[@]}"; do
    shard_id=${GPU_SHARDS[$gpu_id]}
    echo "  GPU $gpu_id -> 分片 $shard_id (子分片: 0-$((PROCESSES_PER_GPU-1)))"
done
echo "========================================="

# 启动所有进程
for gpu_id in "${!GPU_SHARDS[@]}"; do
    shard_id=${GPU_SHARDS[$gpu_id]}
    
    echo ""
    echo "GPU $gpu_id 启动分片 $shard_id 的 $PROCESSES_PER_GPU 个子进程..."
    
    for sub_id in $(seq 0 $((PROCESSES_PER_GPU-1))); do
        echo "  启动: GPU $gpu_id, 分片 $shard_id/$NUM_SHARDS, 子分片 $sub_id/$PROCESSES_PER_GPU"
        
        CUDA_VISIBLE_DEVICES=$gpu_id nohup python scripts/batch_infer_pretrain.py \
            --src-root "$SRC_ROOT" \
            --dst-root "$DST_ROOT" \
            --lipread-text-dir "$TEXT_DIR" \
            --num-shards $NUM_SHARDS \
            --shard-id $shard_id \
            --num-sub-shards $PROCESSES_PER_GPU \
            --sub-shard-id $sub_id \
            --skip-list "$SKIP_LIST" \
            --w-video 2 --w-asr 1.5 --asr-start 270 \
            --gpu-id 0 \
            > nohup-pretrain-gpu${gpu_id}-shard${shard_id}-sub${sub_id}.out 2>&1 &
        
        sleep 1
    done
done

echo ""
echo "所有进程已启动！"
echo ""
echo "监控命令："
echo "  查看进程: ps aux | grep batch_infer_pretrain | grep -v grep"
echo "  查看GPU:  watch -n 1 nvidia-smi"
for gpu_id in "${!GPU_SHARDS[@]}"; do
    shard_id=${GPU_SHARDS[$gpu_id]}
    echo "  查看GPU${gpu_id}日志: tail -f nohup-pretrain-gpu${gpu_id}-shard${shard_id}-sub0.out"
done
echo "  停止所有: pkill -f batch_infer_pretrain"
echo ""

# 显示当前运行的进程
sleep 2
running_count=$(ps aux | grep batch_infer_pretrain | grep -v grep | wc -l)
echo "当前运行的进程: ${running_count} 个"
