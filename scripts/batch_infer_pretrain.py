#!/usr/bin/env python3
"""
批量为 pretrain 数据集生成语音（基于预裁剪的嘴部视频）：
 - 遍历源目录下所有 .mp4 视频
 - 支持两种文本来源：
   * LRS3 模式：从 --lipread-text-dir 目录读取逐视频的 .txt 文件
   * LRS2 模式：从 --tsv-file + --wrd-file 按顺序对齐读取真值文本
 - 自动检测数据集类型并加载对应 ASR 模型（LRS2 / LRS3）
 - 支持分片处理（主分片 + 子分片）
 - 支持跳过已完成样本
 - 完善的日志和错误处理

用法示例（LRS3）：
CUDA_VISIBLE_DEVICES=1 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/pretrain \
    --dst-root /4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/pretrain_generated_audio_test \
    --lipread-text-dir /4T/lipreading_dataset/lrs3_text_video/lrs3_text_seg24s/pretrain \
    --num-shards 8 --shard-id 4 --num-sub-shards 2 --sub-shard-id 1 \
    --skip-list /4T/lipreading_dataset/lrs3_text_video/lrs3_video_seg24s/skiplist-YZWL.txt \
    --gpu-id 0   --workers 4 \
    > ./batch_infer_pretrain1.out 2>&1 &

用法示例（LRS2）：
CUDA_VISIBLE_DEVICES=0 nohup python scripts/batch_infer_pretrain.py \
    --src-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_video_seg16s/main \
    --dst-root /4T/lipreading_dataset/lrs2/lrs2-preprocessed/lrs2/lrs2_generated_audio/train \
    --tsv-file lrs2_dataset/train_gen.tsv \
    --wrd-file lrs2_dataset/train_gen.wrd \
    --num-shards 8 --shard-id 0 --gpu-id 0 --workers 4 \
    > ./batch_infer_lrs2_train0.out 2>&1 &

说明：
 - 输出结构：<dst-root>/<rel_dir>/<video_id>.wav
 - 失败日志保存到：<dst-root>/../pretrain_generate_log/<rel_dir>/<video_id>.log
"""

import argparse
import os
import sys
import json
import traceback
import shutil
import hashlib
import time
from glob import glob
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import soundfile as sf
import matplotlib.image
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
import cv2

import torch.multiprocessing as mp
import contextlib
import io

# 添加项目根目录到路径
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LIPVOICER_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, LIPVOICER_DIR)

from models.model_builder import ModelBuilder
from models.audiovisual_model import AudioVisualModel
import ASR.asr_models as asr_models
from dataloaders.stft import denormalise_mel
from dataloaders.lipreading_utils import *
from hifi_gan.generator import Generator as Vocoder
from hifi_gan import utils as vocoder_utils
from hifi_gan.env import AttrDict
from utils import calc_diffusion_hyperparams, print_size
import torchvision.transforms as transforms

# 全局变量用于多进程
worker_resources = {}

def init_worker(gpu_id, cfg, ckpt_path, dataset_name='LRS3', text_map=None):
    """Worker 初始化：加载模型到指定 GPU。
    dataset_name: 'LRS2' 或 'LRS3'，用于加载对应 ASR 模型。
    text_map: LRS2 模式下的 {video_path: text} 映射。"""
    global worker_resources
    
    # 设置 text_map（跨进程传递）
    if text_map is not None:
        worker_resources['text_map'] = text_map
    
    # 初始化时静默输出
    with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        torch.cuda.set_device(gpu_id)
        
        # 加载模型
        diffusion_hyperparams = calc_diffusion_hyperparams(**cfg.diffusion, fast=True)
        
        builder = ModelBuilder()
        net_lipreading = builder.build_lipreadingnet()
        net_facial = builder.build_facial(fc_out=128, with_fc=True)
        net_diffwave = builder.build_diffwave_model(cfg.melgen)
        net = AudioVisualModel((net_lipreading, net_facial, net_diffwave)).cuda()
        net.eval()
        
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        net.load_state_dict(checkpoint['model_state_dict'])
        
        # 加载 ASR 模型（根据数据集选择）
        asr_guidance_net, tokenizer, decoder = asr_models.get_models(dataset_name)
        
        # 加载声码器
        config_file = os.path.join(LIPVOICER_DIR, 'hifi_gan/config.json')
        with open(config_file) as f:
            data = f.read()
        json_config = json.loads(data)
        h = AttrDict(json_config)
        vocoder = Vocoder(h).cuda()
        checkpoint_file = os.path.join(LIPVOICER_DIR, 'hifi_gan/g_02400000')
        state_dict_g = vocoder_utils.load_checkpoint(checkpoint_file, 'cuda')
        vocoder.load_state_dict(state_dict_g['generator'])
        vocoder.eval()
        vocoder.remove_weight_norm()
        
        # 准备变换
        mouthroi_transform = get_mouthroi_transform()
        face_transform = get_face_image_transform()
        
        worker_resources['net'] = net
        worker_resources['vocoder'] = vocoder
        worker_resources['diffusion_hyperparams'] = diffusion_hyperparams
        worker_resources['asr_guidance_net'] = asr_guidance_net
        worker_resources['tokenizer'] = tokenizer
        worker_resources['decoder'] = decoder
        worker_resources['mouthroi_transform'] = mouthroi_transform
        worker_resources['face_transform'] = face_transform

def worker_process_wrapper(args):
    """Worker 处理函数包装器。
    args 中 lipread_text_dir 可能是 str(路径) 或 None(使用 worker_resources 中的 text_map)。"""
    video_path, src_root, dst_root, lipread_text_dir, staging_root, w_video, w_asr, asr_start, save_intermediates = args
    
    # 捕获该视频处理过程中的所有输出
    log_stream = io.StringIO()
    with contextlib.redirect_stdout(log_stream), contextlib.redirect_stderr(log_stream), torch.no_grad():
        try:
            status, info = run_one_sample(
                video_path,
                src_root,
                dst_root,
                lipread_text_dir,
                staging_root,
                worker_resources['net'],
                worker_resources['vocoder'],
                worker_resources['diffusion_hyperparams'],
                worker_resources['asr_guidance_net'],
                worker_resources['tokenizer'],
                worker_resources['decoder'],
                worker_resources['mouthroi_transform'],
                worker_resources['face_transform'],
                w_video,
                w_asr,
                asr_start,
                save_intermediates
            )
        except Exception:
            status, info = "fail", traceback.format_exc()
    
    log_content = log_stream.getvalue()
    if status == "fail":
        # 保存错误日志到文件
        try:
            rel_path = os.path.relpath(video_path, src_root)
            rel_dir = os.path.dirname(rel_path)
            base_name = os.path.splitext(os.path.basename(rel_path))[0]
            
            # 统一日志目录：<dst-root>/../pretrain_generate_log/
            log_root = os.path.join(os.path.dirname(dst_root), 'pretrain_generate_log')
            log_dir = os.path.join(log_root, rel_dir)
            os.makedirs(log_dir, exist_ok=True)
            
            log_file = os.path.join(log_dir, base_name + '.log')
            with open(log_file, 'w') as f:
                f.write(f"Error:\n{info}\n\n--- Worker Runtime Log ---\n{log_content}")
        except Exception:
            pass
        
        # 如果失败，将捕获的日志摘要返回给主进程显示
        info = f"{info}\n(Log saved to {base_name}.log)"
    
    return video_path, status, info


def get_mouthroi_transform():
    """获取嘴部ROI的预处理变换（使用val/test的配置，无随机性）"""
    crop_size = (88, 88)
    (mean, std) = (0.421, 0.165)
    preprocessing = Compose([
        Normalize(0.0, 255.0),
        CenterCrop(crop_size),
        Normalize(mean, std)
    ])
    return preprocessing


def get_face_image_transform():
    """获取面部图像的预处理变换"""
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    vision_transform_list = [transforms.Resize(224), transforms.ToTensor(), normalize]
    return transforms.Compose(vision_transform_list)


def load_video_frames(video_path: str) -> np.ndarray:
    """从视频文件加载帧序列"""
    cap = cv2.VideoCapture(video_path)
    
    # 检查 FPS
    fps = cap.get(cv2.CAP_PROP_FPS)
    temp_path = None

    if abs(fps - 25.0) > 0.1:
        cap.release()
        # 生成临时文件名
        temp_path = video_path.replace('.mp4', f'.temp_{os.getpid()}.mp4')
        # 调用 ffmpeg 转换
        cmd = f"ffmpeg -y -v error -i {video_path} -filter:v fps=fps=25 {temp_path}"
        ret = os.system(cmd)
        if ret != 0:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise RuntimeError(f"Failed to convert video fps: {video_path}")
        
        # 重新打开转换后的视频
        cap = cv2.VideoCapture(temp_path)

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # 转灰度
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(gray)
    cap.release()

    # 清理临时文件
    if temp_path and os.path.exists(temp_path):
        os.remove(temp_path)

    return np.array(frames)  # [T, H, W]


def find_mp4s(src_root: str):
    """遍历目录找所有mp4文件"""
    for root, _, files in os.walk(src_root):
        for fn in files:
            if fn.lower().endswith('.mp4'):
                yield os.path.join(root, fn)


def sampling(net, diffusion_hyperparams,
            w_video, condition=None, 
            asr_guidance_net=None,
            w_asr=None,
            asr_start=None,
            guidance_text=None,
            tokenizer=None,
            decoder=None
            ):
    """
    根据 p(x_0|x_T) = \prod_{t=1}^T p_{\theta}(x_{t-1}|x_t) 执行完整的采样步骤。
    """
    _dh = diffusion_hyperparams
    T, Alpha, Alpha_bar, Sigma = _dh["T"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"]
    assert len(Alpha) == T
    assert len(Alpha_bar) == T
    assert len(Sigma) == T

    # 对引导文本进行分词并转为张量
    if asr_guidance_net is not None and guidance_text is not None and len(guidance_text) > 0:
        text_tokens = torch.LongTensor(tokenizer.encode(guidance_text))
        text_tokens = text_tokens.unsqueeze(0).cuda()
    else:
        text_tokens = None

    mouthroi, face_image = condition
    # 初始化高斯噪声 x_T
    x = torch.normal(0, 1, size=(mouthroi.shape[0], 80, mouthroi.shape[2]*4)).cuda()
    
    with torch.no_grad():
        # 从 T-1 到 0 进行反向扩散迭代
        for t in range(T-1, -1, -1):
            diffusion_steps = (t * torch.ones((x.shape[0], 1))).cuda()
            
            # 预测噪声 epsilon_theta (条件与无条件)
            epsilon_theta = net(x, mouthroi, face_image, diffusion_steps, cond_drop_prob=0)
            epsilon_theta_uncond = net(x, mouthroi, face_image, diffusion_steps, cond_drop_prob=1)
            
            # 分类器自由引导 (Classifier-Free Guidance)
            epsilon_theta = (1+w_video) * epsilon_theta - w_video * epsilon_theta_uncond
            
            # ASR 引导逻辑 (在指定的步数 t_asr 之后开始)
            if asr_guidance_net is not None and t <= asr_start and text_tokens is not None:
                with torch.enable_grad():
                    length_input = torch.tensor([x.shape[2]]).cuda()
                    inputs = x.detach().requires_grad_(True), length_input
                    targets = text_tokens, torch.tensor([text_tokens.shape[1]]).cuda()
                    asr_guidance_net.device = torch.device("cuda")
                    
                    # 计算 ASR 损失并获取梯度
                    batch_losses = asr_guidance_net.forward_model(inputs, diffusion_steps, targets, compute_metrics=True, verbose=0)[0]
                    asr_grad = torch.autograd.grad(batch_losses["loss"], inputs[0])[0]
                    asr_guidance_net.device = torch.device("cpu")
                
                # 归一化 ASR 梯度并应用到预测的噪声上
                grad_normaliser = torch.norm(epsilon_theta / torch.sqrt(1 - Alpha_bar[t])) / torch.norm(asr_grad)
                epsilon_theta = epsilon_theta + torch.sqrt(1 - Alpha_bar[t]) * w_asr * grad_normaliser * asr_grad

            # 更新 x_{t-1} (根据 DDPM 公式)
            x = (x - (1-Alpha[t])/torch.sqrt(1-Alpha_bar[t]) * epsilon_theta) / torch.sqrt(Alpha[t])
            
            # 如果不是最后一步，添加方差噪声
            if t > 0:
                x = x + Sigma[t] * torch.normal(0, 1, size=x.shape).cuda()

    return x


def _has_existing_audio(dst_root: str, rel_path: str) -> bool:
    """检查目标目录下是否已存在生成的音频文件"""
    base = os.path.splitext(rel_path)[0]  # 去掉 .mp4
    target_wav = os.path.join(dst_root, base + '.wav')
    return os.path.exists(target_wav)


def run_one_sample(
    video_path: str,
    src_root: str,
    dst_root: str,
    lipread_text_dir: str,
    staging_root: str,
    net: nn.Module,
    vocoder: nn.Module,
    diffusion_hyperparams: dict,
    asr_guidance_net,
    tokenizer,
    decoder,
    mouthroi_transform,
    face_transform,
    w_video: float,
    w_asr: float,
    asr_start: int,
    save_intermediates: bool = False,
):
    """
    处理单个样本的推理任务。
    返回 (status, info)；status in {"ok", "skip", "fail"}
    """
    try:
        # 计算相对路径
        rel_path = os.path.relpath(video_path, src_root)  # e.g., "00j9bKdiOjk/00001_00.mp4"
        rel_dir = os.path.dirname(rel_path)  # e.g., "00j9bKdiOjk"
        base_name = os.path.splitext(os.path.basename(rel_path))[0]  # e.g., "00001_00"
        
        # 检查是否已存在输出
        if _has_existing_audio(dst_root, rel_path):
            return ("skip", "existing audio found")
        
        # 读取文本（支持两种来源）
        # LRS3 模式：从 lipread_text_dir 目录读取逐文件 .txt
        # LRS2 模式：从 worker_resources['text_map'] 按视频路径查找
        text_map = worker_resources.get('text_map', None)
        if text_map is not None:
            # LRS2 / WRD 模式
            text = text_map.get(video_path, '')
            if not text:
                return ("fail", f"Text not found in text_map for: {video_path}")
        elif lipread_text_dir is not None:
            # LRS3 / 文件模式（原始逻辑）
            lipread_text_path = os.path.join(lipread_text_dir, rel_dir, base_name + ".txt")
            if not os.path.exists(lipread_text_path):
                return ("fail", f"Lipread text not found: {lipread_text_path}")
            with open(lipread_text_path, 'r') as f:
                text = f.readline().strip()
        else:
            return ("fail", "No text source configured (need --lipread-text-dir or --wrd-file)")
        
        # 加载视频帧
        frames = load_video_frames(video_path)  # [T, H, W]
        if len(frames) == 0:
            return ("fail", f"Failed to load video: {video_path}")
        
        # 应用变换
        mouthroi = mouthroi_transform(frames)  # [T, H, W]
        mouthroi = torch.FloatTensor(mouthroi).unsqueeze(0).unsqueeze(0)  # [1, 1, T, H, W]
        
        # 提取第一帧作为面部图像
        cap = cv2.VideoCapture(video_path)
        ret, first_frame_bgr = cap.read()
        cap.release()
        if not ret:
            return ("fail", f"Failed to read first frame: {video_path}")
        first_frame_rgb = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        face_image = Image.fromarray(first_frame_rgb)
        face_image = face_transform(face_image).unsqueeze(0)  # [1, 3, 224, 224]
        
        # 创建暂存目录
        staging_dir = os.path.join(staging_root, rel_dir)
        # 确保目录存在（多进程下可能需要反复确认）
        if not os.path.exists(staging_dir):
            try:
                os.makedirs(staging_dir, exist_ok=True)
            except OSError:
                pass
        
        # 执行扩散采样生成梅尔频谱
        melspec = sampling(
            net, 
            diffusion_hyperparams,
            w_video,
            condition=(mouthroi.cuda(), face_image.cuda()),
            asr_guidance_net=asr_guidance_net,
            w_asr=w_asr,
            asr_start=asr_start,
            guidance_text=text,
            tokenizer=tokenizer,
            decoder=decoder
        )
        melspec = denormalise_mel(melspec)
        
        # 使用声码器将梅尔频谱转换为音频
        audio = vocoder(melspec)
        audio = audio.squeeze()
        # 归一化音频
        audio = audio / 1.1 / audio.abs().max()
        audio = audio.detach().cpu().numpy()
        
        # 先保存到暂存目录
        staging_wav = os.path.join(staging_dir, base_name + '.wav')
        sf.write(staging_wav, audio, 16000)
        
        # 保存中间结果（可选）
        if save_intermediates:
            melspec_cpu = melspec.squeeze(0).cpu()
            torch.save(melspec_cpu, os.path.join(staging_dir, base_name + '.wav.spec'))
            
            melspec_np = melspec_cpu.numpy()
            matplotlib.image.imsave(os.path.join(staging_dir, base_name + '.png'), melspec_np[::-1])
        
        # 移动到最终目录
        final_dir = os.path.join(dst_root, rel_dir)
        os.makedirs(final_dir, exist_ok=True)
        
        final_wav = os.path.join(final_dir, base_name + '.wav')
        if not os.path.exists(final_wav):
            shutil.move(staging_wav, final_wav)
        
        if save_intermediates:
            for ext in ['.wav.spec', '.png']:
                src = os.path.join(staging_dir, base_name + ext)
                dst = os.path.join(final_dir, base_name + ext)
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.move(src, dst)
        
        # 清理暂存文件
        try:
            for ext in ['.wav', '.wav.spec', '.png']:
                p = os.path.join(staging_dir, base_name + ext)
                if os.path.exists(p):
                    os.remove(p)
            # 注意：在多进程环境下，不要尝试删除 staging_dir 目录
            # 因为其他进程可能正在使用同一个目录（当多个视频位于同一子目录下时）
            # if os.path.isdir(staging_dir) and not os.listdir(staging_dir):
            #     os.rmdir(staging_dir)
        except OSError:
            pass
        
        return ("ok", None)
        
    except Exception as e:
        return ("fail", traceback.format_exc())


def parse_tsv_video_list(tsv_path: str):
    """解析 LRS2 TSV 文件，返回 (视频绝对路径列表, src_root)。
    TSV 格式：首行是 src_root，后续每行 \t 分隔，第 2 列是视频路径。"""
    videos = []
    with open(tsv_path, 'r') as f:
        lines = f.readlines()
    if not lines:
        return [], ''
    src_root = lines[0].strip()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) >= 2:
            vp = parts[1]
            if vp and os.path.exists(vp):
                videos.append(vp)
    return videos, src_root


def build_text_map_from_wrd(wrd_path: str, video_list: list):
    """根据 WRD 文件和视频列表构建 {video_path: text} 映射。
    WRD 每行对应 video_list 中同位置的视频。"""
    with open(wrd_path, 'r') as f:
        texts = [line.strip() for line in f if line.strip()]
    text_map = {}
    for i, vp in enumerate(video_list):
        if i < len(texts):
            text_map[vp] = texts[i]
        else:
            text_map[vp] = ''
    return text_map


def main():
    parser = argparse.ArgumentParser(description='批量推理 pretrain 数据集（预裁剪视频）')
    parser.add_argument('--src-root', required=True, help='源数据根目录（包含预裁剪的嘴部视频）')
    parser.add_argument('--dst-root', required=True, help='输出根目录')
    parser.add_argument('--lipread-text-dir', default=None, help='唇读文本目录（LRS3 模式，每个视频对应一个 .txt）')
    parser.add_argument('--tsv-file', default=None, help='TSV 文件路径（LRS2 模式，提供视频列表及顺序）')
    parser.add_argument('--wrd-file', default=None, help='WRD 文件路径（LRS2 模式，每行真值文本，与 TSV 行对应）')
    parser.add_argument('--dataset', default='auto', choices=['auto', 'LRS2', 'LRS3'],
                        help='数据集类型：auto 自动检测，或显式指定 LRS2/LRS3')
    parser.add_argument('--config-name', default='config', help='配置文件名')
    parser.add_argument('--ckpt-path', default=None, help='模型权重路径（覆盖配置文件）')
    parser.add_argument('--workers', type=int, default=1, help='并行进程数')
    parser.add_argument('--num-shards', type=int, default=1, help='主分片数量')
    parser.add_argument('--shard-id', type=int, default=0, help='主分片ID [0, num-shards)')
    parser.add_argument('--num-sub-shards', type=int, default=1, help='子分片数量')
    parser.add_argument('--sub-shard-id', type=int, default=0, help='子分片ID [0, num-sub-shards)')
    parser.add_argument('--skip-list', type=str, default=None, help='已完成样本清单（每行一个相对路径）')
    parser.add_argument('--w-video', type=float, default=2.0, help='视频引导权重 (w1)')
    parser.add_argument('--w-asr', type=float, default=1.5, help='ASR引导权重 (w2)')
    parser.add_argument('--asr-start', type=int, default=270, help='ASR引导开始步数 (t_asr)')
    parser.add_argument('--save-intermediates', action='store_true', help='保存中间结果（频谱图等）')
    parser.add_argument('--gpu-id', type=int, default=0, help='GPU ID')
    parser.add_argument('--max-samples', type=int, default=0, help='最多处理的样本数（0=不限制）')
    
    args = parser.parse_args()
    
    # ---- 参数校验 ----
    if args.num_shards < 1:
        print(f"num-shards 必须 >= 1，收到: {args.num_shards}")
        sys.exit(2)
    if not (0 <= args.shard_id < args.num_shards):
        print(f"shard-id 必须在 [0, {args.num_shards})，收到: {args.shard_id}")
        sys.exit(2)
    if args.num_sub_shards < 1:
        print(f"num-sub-shards 必须 >= 1，收到: {args.num_sub_shards}")
        sys.exit(2)
    if not (0 <= args.sub_shard_id < args.num_sub_shards):
        print(f"sub-shard-id 必须在 [0, {args.num_sub_shards})，收到: {args.sub_shard_id}")
        sys.exit(2)
    
    # 校验文本来源：至少需要 lipread-text-dir 或 wrd-file 之一
    if args.lipread_text_dir is None and args.wrd_file is None:
        print("错误：需要提供 --lipread-text-dir（LRS3 模式）或 --wrd-file（LRS2 模式）")
        sys.exit(2)
    if args.wrd_file is not None and args.tsv_file is None:
        print("错误：使用 --wrd-file 时必须同时提供 --tsv-file")
        sys.exit(2)
    
    src_root = os.path.abspath(args.src_root)
    dst_root = os.path.abspath(args.dst_root)
    os.makedirs(dst_root, exist_ok=True)
    
    # ---- 确定数据集类型 ----
    if args.dataset != 'auto':
        dataset_name = args.dataset.upper()
    else:
        # 自动检测：检查 src-root 路径中是否包含 LRS2
        if 'LRS2' in src_root.upper() or 'lrs2' in src_root:
            dataset_name = 'LRS2'
        else:
            dataset_name = 'LRS3'
    print(f"数据集类型: {dataset_name}")
    
    # ---- 加载配置 ----
    config_file = os.path.join(LIPVOICER_DIR, 'configs', f'{args.config_name}.yaml')
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件不存在: {config_file}")
    cfg = OmegaConf.load(config_file)
    
    # 覆盖权重路径
    ckpt_path = args.ckpt_path if args.ckpt_path else cfg.generate.ckpt_path
    
    # ---- 收集视频列表 ----
    if args.tsv_file:
        # LRS2 模式：从 TSV 读取有序视频列表
        print(f"从 TSV 文件读取视频列表: {args.tsv_file}")
        all_videos, _ = parse_tsv_video_list(args.tsv_file)
        print(f"TSV 解析到 {len(all_videos)} 个视频")
        if len(all_videos) == 0:
            print("TSV 中没有有效视频，退出。")
            sys.exit(0)
    
    # ---- 构建文本映射 ----
    text_map = None
    lipread_text_dir = None
    if args.wrd_file:
        # LRS2 模式：从 WRD 构建 video_path → text 映射
        print(f"从 WRD 文件构建文本映射: {args.wrd_file}")
        text_map = build_text_map_from_wrd(args.wrd_file, all_videos)
        print(f"文本映射构建完成: {len(text_map)} 条")
        # 存入 worker_resources，供 run_one_sample 读取
        worker_resources['text_map'] = text_map
        lipread_text_dir = None  # 不使用文件目录模式
    else:
        # LRS3 模式：使用逐文件文本目录
        lipread_text_dir = os.path.abspath(args.lipread_text_dir)
        worker_resources['text_map'] = None
        # LRS3 模式仍使用目录遍历
        all_videos = list(find_mp4s(src_root))
        print(f"扫描到 {len(all_videos)} 个视频")
    
    # ---- 加载跳过清单 ----
    skip_set = set()
    if args.skip_list:
        skip_path = os.path.abspath(args.skip_list)
        try:
            with open(skip_path, 'r') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    if os.path.isabs(s):
                        skip_set.add(os.path.abspath(s))
                    else:
                        skip_set.add(os.path.abspath(os.path.join(src_root, s)))
        except Exception as e:
            print(f"警告：读取 --skip-list 失败：{e}")
    if skip_set:
        print(f"加载跳过清单：{len(skip_set)} 条")
    
    # ---- 分片筛选 ----
    def _shard_info(rel_path: str):
        h = hashlib.md5(rel_path.encode('utf-8')).hexdigest()
        val = int(h[:8], 16)
        main_shard = val % args.num_shards
        sub_shard = (val // args.num_shards) % args.num_sub_shards
        return main_shard, sub_shard
    
    jobs = []
    pre_skipped = []
    assigned = 0
    
    for video_path in all_videos:
        rel_path = os.path.relpath(video_path, src_root)
        
        if video_path in skip_set:
            pre_skipped.append(video_path)
            continue
        
        m_shard, s_shard = _shard_info(rel_path)
        if m_shard != args.shard_id:
            continue
        if s_shard != args.sub_shard_id:
            continue
        
        assigned += 1
        if _has_existing_audio(dst_root, rel_path):
            pre_skipped.append(video_path)
        else:
            jobs.append(video_path)
    
    shard_desc = f"{args.shard_id}/{args.num_shards}"
    if args.num_sub_shards > 1:
        shard_desc += f" (sub {args.sub_shard_id}/{args.num_sub_shards})"
    
    print(
        f"总计视频 {len(all_videos)} 个；分片 {shard_desc} 分配到 {assigned} 个。"
        f"其中已存在音频跳过 {len(pre_skipped)}，待处理 {len(jobs)}。\n"
        f"输出根目录: {dst_root}"
    )
    
    if len(jobs) == 0:
        print("无待处理样本，退出。")
        sys.exit(0)
    
    # ---- 计算待处理视频的总时长（用于 RTF 计算）----
    video_duration_map = {}
    if args.tsv_file:
        with open(args.tsv_file, 'r') as f:
            tsv_lines = f.readlines()
        for tl in tsv_lines[1:]:
            tl_parts = tl.strip().split('\t')
            if len(tl_parts) >= 4:
                tl_vp = tl_parts[1] if len(tl_parts) >= 2 else ''
                try:
                    tl_nframes = int(tl_parts[3])
                    video_duration_map[tl_vp] = tl_nframes / 25.0
                except (ValueError, IndexError):
                    pass
    # 限制最大样本数
    if args.max_samples > 0 and len(jobs) > args.max_samples:
        print(f"限制样本数: {len(jobs)} -> {args.max_samples}")
        jobs = jobs[:args.max_samples]
    
    total_job_duration = sum(video_duration_map.get(vp, 0.0) for vp in jobs)
    print(f"待处理视频总时长: {total_job_duration:.1f}s ({total_job_duration/3600:.2f}h)")
    
    # ---- 开始推理 ----
    print(f"使用 GPU {args.gpu_id}")
    inference_start_time = time.time()
    
    import uuid
    staging_root = os.path.join(dst_root, f".staging_{os.getpid()}_{uuid.uuid4().hex[:6]}")
    os.makedirs(staging_root, exist_ok=True)
    
    ok, failed = 0, 0
    failed_list = []
    
    # 准备任务参数
    task_args = []
    for video_path in jobs:
        task_args.append((
            video_path,
            src_root,
            dst_root,
            lipread_text_dir,  # LRS3: 路径字符串; LRS2: None
            staging_root,
            args.w_video,
            args.w_asr,
            args.asr_start,
            args.save_intermediates
        ))

    if args.workers > 1:
        print(f"启动 {args.workers} 个 Worker 进程...")
        mp.set_start_method('spawn', force=True)
        
        with mp.Pool(processes=args.workers,
                     initializer=init_worker,
                     initargs=(args.gpu_id, cfg, ckpt_path, dataset_name, text_map)) as pool:
            with tqdm(total=len(jobs), desc="Processing", unit="video") as pbar:
                for video_path, status, info in pool.imap_unordered(worker_process_wrapper, task_args):
                    if status == "ok":
                        ok += 1
                    elif status == "skip":
                        pre_skipped.append(video_path)
                    else:
                        failed += 1
                        failed_list.append((video_path, info))
                        pbar.write(f"[FAIL] {video_path}")
                    
                    pbar.update(1)
                    pbar.set_postfix(ok=ok, fail=failed, skip=len(pre_skipped))
    else:
        print("单进程模式运行...")
        init_worker(args.gpu_id, cfg, ckpt_path, dataset_name)
        
        with tqdm(total=len(jobs), desc="Processing", unit="video") as pbar:
            for args_tuple in task_args:
                video_path, status, info = worker_process_wrapper(args_tuple)
                
                if status == "ok":
                    ok += 1
                elif status == "skip":
                    pre_skipped.append(video_path)
                else:
                    failed += 1
                    failed_list.append((video_path, info))
                    pbar.write(f"[FAIL] {video_path}")
                
                pbar.update(1)
                pbar.set_postfix(ok=ok, fail=failed, skip=len(pre_skipped))
    
    # ---- 清理 ----
    try:
        if os.path.isdir(staging_root):
            shutil.rmtree(staging_root, ignore_errors=True)
    except Exception:
        pass
    
    # ---- 汇总 ----
    inference_elapsed = time.time() - inference_start_time
    total = ok + failed + len(pre_skipped)
    print("\n==== 批处理汇总 ====")
    print(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}")
    print(f"推理总耗时: {inference_elapsed:.1f}s ({inference_elapsed/3600:.2f}h)")
    if total_job_duration > 0 and ok > 0:
        # RTF = 处理时间 / 音频总时长
        rtf = inference_elapsed / total_job_duration
        print(f"\n==== RTF (Real-Time Factor) ====")
        print(f"RTF = {rtf:.4f}")
        print(f"  推理时间: {inference_elapsed:.1f}s")
        print(f"  视频总时长: {total_job_duration:.1f}s")
        print(f"  含义: 处理 1 秒视频需要 {rtf:.2f} 秒")
    
    if failed_list:
        print("\n失败清单：")
        for idx, (vid, err) in enumerate(failed_list[:10], 1):
            print(f"[{idx}] {vid}")
        if len(failed_list) > 10:
            print(f"... 还有 {len(failed_list) - 10} 个失败样本")
    
    # 保存汇总日志
    try:
        summary_path = os.path.join(dst_root, 'batch_summary.log')
        with open(summary_path, 'w') as f:
            f.write(f"总数: {total} | 成功: {ok} | 失败: {failed} | 跳过: {len(pre_skipped)}\n")
            if failed_list:
                f.write("\n失败清单：\n")
                for vid, err in failed_list:
                    f.write(f"{vid}\n")
    except Exception:
        pass
    
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
