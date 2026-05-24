#!/usr/bin/env python3
"""
优化版的批量推理脚本：
 - 每个 Worker 进程只加载一次模型，避免重复加载导致的 CPU 和 I/O 瓶颈。
 - 保持与 inference_pre_cropped.py 完全一致的推理逻辑。
 - 支持分片、子分片和跳过清单。
"""

import os
import sys
import json
import time
import shutil
import hashlib
import argparse
import traceback
import subprocess
import warnings
import contextlib
import io
from typing import List, Tuple

import numpy as np
import torch
import cv2
import soundfile as sf
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# 将项目根目录添加到 sys.path
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LIPVOICER_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, LIPVOICER_DIR)

# 导入原有的模型和工具
from dataloaders.video_reader import VideoReader
from models.model_builder import ModelBuilder
from models.audiovisual_model import AudioVisualModel
import ASR.asr_models as asr_models
from dataloaders.stft import denormalise_mel
import torchvision.transforms as transforms
from dataloaders.lipreading_utils import *
from hifi_gan.generator import Generator as Vocoder
from hifi_gan import utils as vocoder_utils
from hifi_gan.env import AttrDict
from mouthroi_processing.pipelines.pipeline import InferencePipeline
from utils import print_size, calc_diffusion_hyperparams

# 导入原脚本中的辅助函数
from inference_pre_cropped import (
    get_mouthroi_transform, 
    get_face_image_transform, 
    load_frame, 
    sampling
)

warnings.filterwarnings("ignore")

class LipVoicerWorker:
    def __init__(self, cfg, device='cuda'):
        self.cfg = cfg
        self.device = device
        
        # 1. 加载 AVSR 唇读模型
        print(f"[{os.getpid()}] 加载 AVSR 唇读模型...")
        config_filename = os.path.join(LIPVOICER_DIR, "mouthroi_processing/configs/LRS3_V_WER19.1.ini")
        self.avsr_pipeline = InferencePipeline(config_filename, device=self.device, detector='retinaface', face_track=False)
        
        # 2. 加载 MelGen 扩散模型
        print(f"[{os.getpid()}] 加载 MelGen 扩散模型...")
        self.diffusion_hyperparams = calc_diffusion_hyperparams(**cfg.diffusion, fast=True)
        builder = ModelBuilder()
        net_lipreading = builder.build_lipreadingnet()
        net_facial = builder.build_facial(fc_out=128, with_fc=True)
        net_diffwave = builder.build_diffwave_model(cfg.melgen)
        self.melgen_net = AudioVisualModel((net_lipreading, net_facial, net_diffwave)).to(self.device)
        
        checkpoint = torch.load(cfg.generate.ckpt_path, map_location='cpu')
        self.melgen_net.load_state_dict(checkpoint['model_state_dict'])
        self.melgen_net.eval()
        
        # 3. 加载 ASR 引导模型
        print(f"[{os.getpid()}] 加载 ASR 引导模型...")
        self.asr_guidance_net, self.tokenizer, self.decoder = asr_models.get_models('LRS3')
        
        # 4. 加载 HiFi-GAN 声码器
        print(f"[{os.getpid()}] 加载 HiFi-GAN 声码器...")
        config_file = os.path.join(LIPVOICER_DIR, 'hifi_gan/config.json')
        with open(config_file) as f:
            json_config = json.loads(f.read())
        h = AttrDict(json_config)
        self.vocoder = Vocoder(h).to(self.device)
        checkpoint_file = os.path.join(LIPVOICER_DIR, 'hifi_gan/g_02400000')
        state_dict_g = vocoder_utils.load_checkpoint(checkpoint_file, self.device)
        self.vocoder.load_state_dict(state_dict_g['generator'])
        self.vocoder.eval()
        self.vocoder.remove_weight_norm()
        
        # 预处理变换
        self.mouthroi_transform = get_mouthroi_transform()
        self.face_image_transform = get_face_image_transform()

    def predict_text(self, video_path, output_dir):
        # 检查 FPS
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        current_video = video_path
        if abs(fps - 25) > 0.1:
            video_25 = video_path.replace('.mp4', '_25fps.mp4')
            subprocess.run(f"ffmpeg -y -i {video_path} -filter:v fps=fps=25 {video_25}", shell=True, capture_output=True)
            current_video = video_25

        video_rgb = self.avsr_pipeline.dataloader.load_video(current_video)
        if video_rgb.ndim == 4 and video_rgb.shape[-1] == 3:
            gray_list = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in video_rgb]
            video_gray = np.stack(gray_list, axis=0)
        else:
            video_gray = np.squeeze(video_rgb)

        video_tensor = torch.tensor(video_gray)
        video_transformed = self.avsr_pipeline.dataloader.video_transform(video_tensor)
        transcript = self.avsr_pipeline.model.infer(video_transformed).lower()
        
        if current_video != video_path and os.path.exists(current_video):
            os.remove(current_video)
            
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'lipreading_prediction.txt'), 'w') as f:
            f.write(transcript)
        return transcript

    def process_one(self, video_path, save_dir):
        base = os.path.splitext(os.path.basename(video_path))[0]
        
        # 1. 唇读
        try:
            text = self.predict_text(video_path, save_dir)
        except Exception as e:
            return False, f"Lipreading failed: {str(e)}"
            
        if not text or len(text.strip()) == 0:
            return False, "Empty transcript"

        # 2. 加载数据
        try:
            video_reader = VideoReader(video_path, 1)
            start_pts, time_base, total_num_frames = video_reader._compute_video_stats()
            video_frames = video_reader.read_video_only(start_pts, total_num_frames)
            mouthroi = np.array([frame.to_ndarray() for frame in video_frames])
            mouthroi = self.mouthroi_transform(mouthroi)
            mouthroi = torch.tensor(mouthroi, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
            
            face_image = load_frame(video_path)
            face_image = self.face_image_transform(face_image).unsqueeze(0).to(self.device)
        except Exception as e:
            return False, f"Data loading failed: {str(e)}"

        # 3. 采样生成 Mel
        try:
            melspec = sampling(
                self.melgen_net, self.diffusion_hyperparams,
                self.cfg.generate.w_video,
                condition=(mouthroi, face_image),
                asr_guidance_net=self.asr_guidance_net,
                w_asr=self.cfg.generate.w_asr,
                asr_start=self.cfg.generate.asr_start,
                guidance_text=text,
                tokenizer=self.tokenizer,
                decoder=self.decoder
            )
            melspec = denormalise_mel(melspec)
        except Exception as e:
            return False, f"Sampling failed: {str(e)}"

        # 4. 声码器生成音频
        try:
            audio = self.vocoder(melspec).squeeze()
            audio = audio / 1.1 / audio.abs().max()
            audio_path = os.path.join(save_dir, f"{base}.wav")
            sf.write(audio_path, audio.cpu().numpy(), 16000)
            
            # 5. 合并视频 (可选，根据原脚本逻辑)
            # subprocess.call(f"ffmpeg -y -i {video_path} -i {audio_path} -c:v copy -map 0:v:0 -map 1:a:0 {os.path.join(save_dir, base + '.mp4')}", shell=True)
        except Exception as e:
            return False, f"Vocoder/FFmpeg failed: {str(e)}"

        return True, None

# 全局变量，用于在子进程中持久化模型
_worker = None

def init_worker(cfg, cpu_threads):
    """子进程初始化函数：加载模型"""
    global _worker
    os.chdir(LIPVOICER_DIR)
    torch.set_num_threads(cpu_threads)
    
    # 初始化时静默输出
    with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            _worker = LipVoicerWorker(cfg)
        except Exception as e:
            print(f"Worker init failed: {str(e)}")

def process_single_video(video_path, staging_root, src_root, dst_root):
    """处理单个视频的任务函数"""
    global _worker
    if _worker is None:
        return video_path, "fail", "Worker not initialized", 0
    
    start_time = time.time()
    base = os.path.splitext(os.path.basename(video_path))[0]
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    staging_save_dir = os.path.join(staging_root, rel_dir if rel_dir != "." else "", base)
    os.makedirs(staging_save_dir, exist_ok=True)
    
    # 捕获该视频处理过程中的所有输出
    log_stream = io.StringIO()
    with contextlib.redirect_stdout(log_stream), contextlib.redirect_stderr(log_stream), torch.no_grad():
        try:
            success, err = _worker.process_one(video_path, staging_save_dir)
        except Exception:
            success, err = False, traceback.format_exc()
    
    log_content = log_stream.getvalue()
    duration = time.time() - start_time
    
    if success:
        final_save_dir = build_save_dir(dst_root, src_root, video_path)
        os.makedirs(final_save_dir, exist_ok=True)
        src_wav = os.path.join(staging_save_dir, f"{base}.wav")
        dst_wav = os.path.join(final_save_dir, f"{base}.wav")
        if os.path.exists(src_wav):
            shutil.move(src_wav, dst_wav)
        shutil.rmtree(staging_save_dir, ignore_errors=True)
        return video_path, "ok", None, duration
    else:
        # 失败时保留日志
        subset = os.path.basename(src_root)
        logs_root = os.path.join(os.path.dirname(src_root), f"{subset}_generate_log")
        final_log_dir = os.path.join(logs_root, rel_dir if rel_dir != "." else "")
        os.makedirs(final_log_dir, exist_ok=True)
        
        error_msg = f"{err}\n\n--- Runtime Log ---\n{log_content}"
        with open(os.path.join(final_log_dir, f"{base}.log"), 'w') as f:
            f.write(error_msg)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return video_path, "fail", error_msg, duration

def find_mp4s(src_root: str):
    for root, _, files in os.walk(src_root):
        for fn in files:
            if fn.lower().endswith('.mp4'):
                yield os.path.join(root, fn)

def build_save_dir(dst_root: str, src_root: str, video_path: str) -> str:
    rel_dir = os.path.relpath(os.path.dirname(video_path), src_root)
    return dst_root if rel_dir == "." else os.path.join(dst_root, rel_dir)

def _has_existing_audio(save_dir: str, video_path: str) -> bool:
    base = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.exists(os.path.join(save_dir, f"{base}.wav"))

def _shard_info(path: str, src_root: str, num_shards: int, num_sub_shards: int):
    rel = os.path.relpath(path, src_root)
    h = hashlib.md5(rel.encode('utf-8')).hexdigest()
    val = int(h[:8], 16)
    return val % num_shards, (val // num_shards) % num_sub_shards

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src-root', required=True)
    parser.add_argument('--dst-root', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--cpu-threads', type=int, default=1, help='每个 Worker 进程使用的 CPU 线程数。')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--num-sub-shards', type=int, default=1)
    parser.add_argument('--sub-shard-id', type=int, default=0)
    parser.add_argument('--skip-list', type=str, default=None)
    args = parser.parse_args()

    # 加载 Hydra 配置
    from hydra import initialize, compose
    from omegaconf import OmegaConf
    initialize(version_base=None, config_path="../configs")
    cfg = compose(config_name="config")
    # 允许修改配置对象（解决 model_builder.py 中的 .pop() 报错）
    OmegaConf.set_struct(cfg, False)

    src_root = os.path.abspath(args.src_root)
    dst_root = os.path.abspath(args.dst_root)
    staging_root = os.path.join(dst_root, ".staging")
    
    skip_set = set()
    if args.skip_list and os.path.exists(args.skip_list):
        with open(args.skip_list, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    skip_set.add(os.path.abspath(os.path.join(src_root, line)) if not os.path.isabs(line) else os.path.abspath(line))

    jobs = []
    pre_skipped_list = []
    total_found = 0
    assigned_to_shard = 0

    for vp in find_mp4s(src_root):
        total_found += 1
        vp_abs = os.path.abspath(vp)
        
        # 1. 检查是否在 skip-list 中
        if vp_abs in skip_set:
            pre_skipped_list.append(vp_abs)
            continue
        
        # 2. 检查是否属于当前分片
        m_shard, s_shard = _shard_info(vp_abs, src_root, args.num_shards, args.num_sub_shards)
        if m_shard != args.shard_id or s_shard != args.sub_shard_id:
            continue
            
        assigned_to_shard += 1
        
        # 3. 检查是否已经生成过音频
        save_dir = build_save_dir(dst_root, src_root, vp_abs)
        if _has_existing_audio(save_dir, vp_abs):
            pre_skipped_list.append(vp_abs)
        else:
            jobs.append((vp_abs, save_dir))

    shard_desc = f"{args.shard_id}/{args.num_shards}"
    if args.num_sub_shards > 1:
        shard_desc += f" (sub {args.sub_shard_id}/{args.num_sub_shards})"

    print(f"总计发现 {total_found} 个视频；分片 {shard_desc} 分配到 {assigned_to_shard} 个任务。")
    print(f"其中已跳过（在清单中或已存在音频）: {len(pre_skipped_list)}，待处理: {len(jobs)}。")
    print(f"输出根目录: {dst_root}")

    if not jobs:
        print("没有需要处理的任务，退出。")
        return

    ok, failed = 0, 0
    failed_list = []

    # 使用 initializer 在每个进程启动时加载一次模型
    with ProcessPoolExecutor(
        max_workers=args.workers, 
        initializer=init_worker, 
        initargs=(cfg, args.cpu_threads)
    ) as executor:
        # 逐个提交任务，以便 tqdm 能够实时更新
        futures = {
            executor.submit(process_single_video, vp, staging_root, src_root, dst_root): vp 
            for vp, _ in jobs
        }
        
        with tqdm(total=len(jobs), desc="Processing", unit="video", mininterval=1.0) as pbar:
            for future in as_completed(futures):
                vp_orig = futures[future]
                try:
                    vp_res, status, info, duration = future.result()
                    if status == "ok":
                        ok += 1
                    else:
                        failed += 1
                        failed_list.append((vp_res, info))
                        pbar.write(f"[FAIL] {vp_res}")
                    
                    # 统一更新状态，设置 refresh=False 避免 set_postfix 额外触发一次打印
                    pbar.set_postfix(ok=ok, fail=failed, last_time=f"{duration:.1f}s", refresh=False)
                    pbar.update(1)
                except Exception as e:
                    pbar.write(f"Task for {vp_orig} crashed: {e}\n{traceback.format_exc()}")
                    failed += 1
                    pbar.update(1)

    # 汇总输出
    total = ok + failed + len(pre_skipped_list)
    print("\n==== 批处理汇总（优化版） ====")
    print(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped_list)}")
    
    if failed_list:
        print("\n失败清单：")
        for idx, (vp, err) in enumerate(failed_list[:10], 1): # 仅列出前10个
            print(f"[{idx}] {vp}\n--- 错误日志 ---\n{err[:500]}...\n")
        if len(failed_list) > 10:
            print(f"... 还有 {len(failed_list)-10} 个失败任务，详见日志目录。")

    # 写入汇总日志
    try:
        summary_path = os.path.join(dst_root, 'batch_summary_optimized.log')
        with open(summary_path, 'w') as f:
            f.write(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped_list)}\n")
            if pre_skipped_list:
                f.write("\n跳过清单：\n")
                for vp in pre_skipped_list:
                    f.write(f"{vp}\n")
            if failed_list:
                f.write("\n失败清单：\n")
                for vp, err in failed_list:
                    f.write(f"{vp}\n{err}\n{'-'*40}\n")
    except Exception:
        pass

    # 清理 .staging
    shutil.rmtree(staging_root, ignore_errors=True)

if __name__ == '__main__':
    main()
