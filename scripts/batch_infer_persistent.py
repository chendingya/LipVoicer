#!/usr/bin/env python3
"""
高效批量推理脚本（Persistent Worker 模式）
- 解决原脚本对每个视频启动新进程导致显存利用率低、IO瓶颈的问题。
- 在每个 Worker 进程中只加载一次模型，然后循环处理分配到的视频。
- 支持多进程并行（建议每张卡跑 1-4 个 worker，视显存而定）。

用法：
  python scripts/batch_infer_persistent.py \
      --src-root /path/to/src \
      --dst-root /path/to/dst \
      --workers 4 \
      --num-shards 8 \
      --shard-id 0 \
      --skip-list /path/to/skip.txt
"""

import os
import sys
import argparse
import hashlib
import traceback
import torch
import json
import soundfile as sf
import subprocess
import numpy as np
import shutil
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from omegaconf import OmegaConf
import cv2
import hydra

# 确保可以导入项目根目录的模块
sys.path.append(os.getcwd())

# 导入必要的模块
try:
    from inference_pre_cropped import (
        get_mouthroi_transform,
        get_face_image_transform,
        load_frame,
        sampling,
        ModelBuilder,
        AudioVisualModel,
        asr_models,
        denormalise_mel,
        Vocoder,
        vocoder_utils,
        AttrDict,
        calc_diffusion_hyperparams,
        print_size,
        VideoReader
    )
    from mouthroi_processing.pipelines.pipeline import InferencePipeline
except ImportError:
    print("错误：无法导入 inference_pre_cropped 或相关模块。请确保在 LipVoicer 项目根目录下运行此脚本。")
    sys.exit(1)

# 全局模型缓存（每个 Worker 进程独立一份）
MODEL_CACHE = {}

def init_worker(cfg_dict):
    """Worker 初始化：加载所有模型到显存"""
    try:
        # 重定向 Worker 进程的 stdout/stderr，抑制所有输出
        sys.stdout = open(os.devnull, 'w')
        sys.stderr = open(os.devnull, 'w')
        
        # 禁用子进程中的 tqdm
        import inference_pre_cropped
        inference_pre_cropped.tqdm = lambda x, **kwargs: x
        
        cfg = OmegaConf.create(cfg_dict)
        
        # 默认使用 GPU 0 (由 CUDA_VISIBLE_DEVICES 控制)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.cuda.set_device(0)

        # 1. 加载 MelGen 模型
        diffusion_hyperparams = calc_diffusion_hyperparams(**cfg.diffusion, fast=True)
        builder = ModelBuilder()
        net_lipreading = builder.build_lipreadingnet()
        net_facial = builder.build_facial(fc_out=128, with_fc=True)
        net_diffwave = builder.build_diffwave_model(cfg.melgen)
        net = AudioVisualModel((net_lipreading, net_facial, net_diffwave)).to(device)
        net.eval()
        
        # 加载 checkpoint
        ckpt_path = cfg.generate.ckpt_path
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            net.load_state_dict(checkpoint['model_state_dict'])
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # 2. 加载 ASR 模型 (用于 Guidance)
        asr_guidance_net, tokenizer, decoder = asr_models.get_models('LRS3')
        
        # 3. 加载 HiFi-GAN Vocoder
        config_file = 'hifi_gan/config.json'
        with open(config_file) as f:
            json_config = json.loads(f.read())
        h = AttrDict(json_config)
        vocoder = Vocoder(h).to(device)
        state_dict_g = vocoder_utils.load_checkpoint('hifi_gan/g_02400000', 'cuda')
        vocoder.load_state_dict(state_dict_g['generator'])
        vocoder.eval()
        vocoder.remove_weight_norm()

        # 4. 加载 Lipreading Pipeline (用于从视频预测文本)
        # 注意：原代码 predict_text_from_mouthroi 每次都重新初始化 pipeline，这里改为持久化
        lip_config = "mouthroi_processing/configs/LRS3_V_WER19.1.ini"
        lip_pipeline = InferencePipeline(lip_config, device='cuda', detector='retinaface', face_track=False)

        # 存入全局缓存
        MODEL_CACHE['net'] = net
        MODEL_CACHE['diffusion_hyperparams'] = diffusion_hyperparams
        MODEL_CACHE['asr'] = (asr_guidance_net, tokenizer, decoder)
        MODEL_CACHE['vocoder'] = vocoder
        MODEL_CACHE['lip_pipeline'] = lip_pipeline
        MODEL_CACHE['cfg'] = cfg
        
    except Exception as e:
        # Worker 初始化失败会导致进程无法启动，但不打印到 nohup
        raise

def predict_text_cached(video_filename, output_directory):
    """使用缓存的 pipeline 进行唇读"""
    pipeline = MODEL_CACHE['lip_pipeline']
    
    # 确保 25fps (与原逻辑一致)
    cap = cv2.VideoCapture(video_filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()  # 显式释放 VideoCapture，防止内存泄漏
    
    if fps != 25:
        video_filename25 = video_filename.replace('.mp4', '25fps.mp4')
        # print(f'Converting {video_filename} to 25fps...')
        os.system(f"ffmpeg -y -i {video_filename} -filter:v fps=fps=25 {video_filename25} >/dev/null 2>&1")
        os.system(f"mv {video_filename25} {video_filename}")

    # 加载视频
    video_rgb = pipeline.dataloader.load_video(video_filename)

    # 转灰度
    if video_rgb.ndim == 4 and video_rgb.shape[-1] == 3:
        gray_list = []
        for f in video_rgb:
            gray_list.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))
        video_gray = np.stack(gray_list, axis=0)
        del gray_list  # 立即释放
    elif video_rgb.ndim == 3:
        video_gray = video_rgb
    else:
        video_gray = np.squeeze(video_rgb)

    video_tensor = torch.tensor(video_gray)
    video_transformed = pipeline.dataloader.video_transform(video_tensor)

    # 确保推理过程不产生梯度
    with torch.no_grad():
        transcript = pipeline.model.infer(video_transformed).lower()
    
    # 显式清理所有中间张量
    del video_rgb, video_gray, video_tensor, video_transformed
    torch.cuda.empty_cache()
    
    # 保存预测文本
    try:
        os.makedirs(output_directory, exist_ok=True)
        with open(os.path.join(output_directory, 'lipreading_prediction.txt'), 'w') as f:
            f.write(transcript)
    except:
        pass
        
    return transcript

def process_one_video(task):
    """处理单个视频的任务函数"""
    video_path, dst_root, src_root = task
    
    # 计算相对路径和目录
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    if rel_dir == ".":
        save_dir = dst_root
        staging_save_dir = os.path.join(dst_root, ".staging")
    else:
        save_dir = os.path.join(dst_root, rel_dir)
        staging_save_dir = os.path.join(dst_root, ".staging", rel_dir)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # 确保最终目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 准备 Staging 输出目录
    # inference 内部会使用 output_directory 作为基准
    # 我们让它输出到 .staging/rel_dir/base_name
    output_directory = os.path.join(staging_save_dir, base_name)
    os.makedirs(output_directory, exist_ok=True)

    try:
        # 从缓存获取模型
        net = MODEL_CACHE['net']
        dh = MODEL_CACHE['diffusion_hyperparams']
        asr_guidance_net, tokenizer, decoder = MODEL_CACHE['asr']
        vocoder = MODEL_CACHE['vocoder']
        cfg = MODEL_CACHE['cfg']
        
        # 整个推理过程使用 no_grad（与原脚本的 @torch.no_grad() 装饰器效果一致）
        with torch.no_grad():
            # 1. 唇读
            try:
                text = predict_text_cached(video_path, output_directory)
            except Exception as e:
                return "fail", f"Lipreading failed: {e}"

            if not text or len(text.strip()) == 0:
                return "fail", "Empty transcript"

            # 2. 准备 Guidance 目录
            w_video = cfg.generate.w_video
            w_asr = cfg.generate.w_asr
            asr_start = cfg.generate.asr_start
            guidance_dir_name = f"w1={w_video}_w2={w_asr}_asr_start={asr_start}"
            output_directory_with_guidance = os.path.join(output_directory, guidance_dir_name)
            os.makedirs(output_directory_with_guidance, exist_ok=True)

            # 3. 准备输入数据
            # 加载 mouthroi
            video_reader = VideoReader(video_path, 1)
            start_pts, time_base, total_num_frames = video_reader._compute_video_stats()
            video_frames = video_reader.read_video_only(start_pts, total_num_frames)
            mouthroi = np.array([frame.to_ndarray() for frame in video_frames])
            
            mouthroi_transform = get_mouthroi_transform()
            mouthroi = mouthroi_transform(mouthroi)
            mouthroi = torch.tensor(mouthroi, dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()
            
            # 加载 face_image
            face_image_transform = get_face_image_transform()
            face_image = load_frame(video_path)
            face_image = face_image_transform(face_image)
            face_image = face_image.unsqueeze(0).float().cuda()

            # 4. Diffusion 生成 MelSpec
            melspec = sampling(net, 
                            dh,
                            w_video,
                            condition=(mouthroi, face_image),
                            asr_guidance_net=asr_guidance_net,
                            w_asr=w_asr,
                            asr_start=asr_start,
                            guidance_text=text,
                            tokenizer=tokenizer,
                            decoder=decoder
                            )
            melspec = denormalise_mel(melspec)
            
            # 立即清理不再使用的输入数据
            del mouthroi, face_image, video_reader, video_frames
            torch.cuda.empty_cache()

            # 保存 melspec (临时保存到 staging)
            torch.save(melspec.squeeze(0).cpu(), os.path.join(output_directory_with_guidance, base_name + '.wav.spec'))

            # 5. Vocoder 生成音频 (临时保存到 staging)
            audio = vocoder(melspec)
            del melspec  # 立即释放 melspec
            torch.cuda.empty_cache()
            
            audio = audio.squeeze()
            audio = audio / 1.1 / audio.abs().max()
            audio = audio.cpu().numpy()
            
            wav_filename = f"{base_name}.wav"
            wav_path = os.path.join(output_directory_with_guidance, wav_filename)
            sf.write(wav_path, audio, 16000)

        # 6. 移动产物并清理
        final_wav_path = os.path.join(save_dir, wav_filename)
        
        if os.path.exists(wav_path):
            # 移动 wav 到最终目录
            shutil.move(wav_path, final_wav_path)
            
            # 清理 staging 目录
            try:
                shutil.rmtree(output_directory)
                # 尝试清理上层空目录
                if os.path.isdir(staging_save_dir) and not os.listdir(staging_save_dir):
                    os.rmdir(staging_save_dir)
            except OSError:
                pass
            
            # 显式清理显存（关键：防止显存泄漏）
            # 只删除存在的变量
            if 'audio' in locals():
                del audio
            # mouthroi, face_image, video_reader, video_frames, melspec 已在之前释放
            torch.cuda.empty_cache()
                
            return "ok", None
        else:
            raise FileNotFoundError("Generated wav file not found in staging")

    except Exception as e:
        # 异常时也要清理显存（关键：防止失败时的内存泄漏）
        try:
            # 尝试清理可能存在的张量
            import gc
            if 'mouthroi' in dir(): del mouthroi
            if 'face_image' in dir(): del face_image  
            if 'melspec' in dir(): del melspec
            if 'audio' in dir(): del audio
            if 'video_reader' in dir(): del video_reader
            if 'video_frames' in dir(): del video_frames
            gc.collect()
            torch.cuda.empty_cache()
        except:
            pass
        
        # 异常处理与日志记录
        tb = traceback.format_exc()
        subset = os.path.basename(src_root)
        logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
        rel_subdir = os.path.relpath(os.path.dirname(video_path), src_root)
        final_log_dir = os.path.join(logs_root, rel_subdir if rel_subdir != "." else "")
        os.makedirs(final_log_dir, exist_ok=True)
        
        try:
            with open(os.path.join(final_log_dir, f"{base_name}.log"), 'w') as f:
                f.write(tb)
        except:
            pass
            
        # 失败时清理 staging 和显存
        try:
            if os.path.exists(output_directory):
                shutil.rmtree(output_directory)
        except:
            pass
        
        # 清理可能分配的显存
        try:
            torch.cuda.empty_cache()
        except:
            pass
            
        return "fail", str(e)

def find_mp4s(src_root):
    mp4s = []
    for root, _, files in os.walk(src_root):
        for fn in files:
            if fn.endswith('.mp4'):
                mp4s.append(os.path.join(root, fn))
    return mp4s

def build_save_dir(dst_root, src_root, video_path):
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    if rel_dir == ".":
        return dst_root
    return os.path.join(dst_root, rel_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src-root', required=True)
    parser.add_argument('--dst-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--skip-list', type=str, default=None)
    args = parser.parse_args()

    # 加载 Hydra 配置 (从 configs/config.yaml)
    # 注意：这里假设运行目录在 LipVoicer 根目录
    hydra.initialize(version_base=None, config_path="../configs")
    cfg = hydra.compose(config_name="config")
    
    # 转换为 dict 以便传递给 worker
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)

    # 扫描文件
    print("扫描视频文件...")
    all_videos = find_mp4s(args.src_root)
    print(f"找到 {len(all_videos)} 个视频")

    # 加载 skip list
    skip_set = set()
    if args.skip_list and os.path.exists(args.skip_list):
        with open(args.skip_list, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    skip_set.add(line)
        print(f"加载 Skip List: {len(skip_set)} 条")

    # 分片与过滤
    tasks = []
    src_root_abs = os.path.abspath(args.src_root)
    dst_root_abs = os.path.abspath(args.dst_root)
    
    for vp in all_videos:
        # 1. Skip List 过滤
        rel_path = os.path.relpath(vp, src_root_abs)
        if rel_path in skip_set:
            continue
            
        # 2. 分片过滤
        h = hashlib.md5(rel_path.encode('utf-8')).hexdigest()
        shard = int(h[:8], 16) % args.num_shards
        if shard != args.shard_id:
            continue
            
        # 3. 检查是否已存在 (可选，双重保险)
        save_dir = build_save_dir(dst_root_abs, src_root_abs, vp)
        base_name = os.path.splitext(os.path.basename(vp))[0]
        if os.path.exists(os.path.join(save_dir, f"{base_name}.wav")):
            continue
            
        tasks.append((vp, dst_root_abs, src_root_abs))

    print(f"本分片 ({args.shard_id}/{args.num_shards}) 待处理任务数: {len(tasks)}")

    if not tasks:
        print("没有任务需要处理。")
        return

    # 启动并行处理
    # 注意：initializer 会在每个进程启动时调用一次，加载模型
    print(f"启动 {args.workers} 个 Worker 进程（模型加载中，请稍候...）", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(cfg_dict,)) as executor:
        futures = {executor.submit(process_one_video, task): task for task in tasks}
        
        success_count = 0
        fail_count = 0
        failed_list = []
        
        # 使用 tqdm 显示进度条，带实时统计
        # 注意：进度条的 n 值应该等于 success_count + fail_count
        pbar = tqdm(total=len(tasks), desc="处理进度", unit="video")
        for future in as_completed(futures):
            video_path, _, _ = futures[future]
            try:
                status, msg = future.result()
                if status == "ok":
                    success_count += 1
                else:
                    fail_count += 1
                    failed_list.append(os.path.basename(video_path))
            except Exception as e:
                fail_count += 1
                failed_list.append(os.path.basename(video_path))
            
            # 先更新统计，确保进度条数字和统计一致
            processed = success_count + fail_count
            pbar.n = processed  # 直接设置进度条位置
            pbar.set_postfix({"成功": success_count, "失败": fail_count})
            pbar.refresh()  # 刷新显示
        
        pbar.close()

    # 汇总统计（与原脚本格式一致）
    pre_skipped_count = 0
    for vp in all_videos:
        rel_path = os.path.relpath(vp, src_root_abs)
        if rel_path in skip_set:
            pre_skipped_count += 1
            continue
        save_dir = build_save_dir(dst_root_abs, src_root_abs, vp)
        base_name = os.path.splitext(os.path.basename(vp))[0]
        if os.path.exists(os.path.join(save_dir, f"{base_name}.wav")):
            pre_skipped_count += 1
    
    total = success_count + fail_count + pre_skipped_count
    print("\n==== 批处理汇总 ====")
    print(f"本分片 (shard-id={args.shard_id}/{args.num_shards}) 处理结果：")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"  已跳过: {pre_skipped_count}")
    print(f"  总计: {total}")
    
    if failed_list:
        print(f"\n失败样本示例 (前10个):")
        for fname in failed_list[:10]:
            print(f"  - {fname}")
        if len(failed_list) > 10:
            print(f"  ... 共 {len(failed_list)} 个失败")
    
    subset = os.path.basename(src_root_abs)
    logs_root = os.path.join(os.path.dirname(src_root_abs), f"{subset}_generate_log")
    print(f"\n详细失败日志已保存到: {logs_root}")

from concurrent.futures import as_completed

if __name__ == '__main__':
    main()
