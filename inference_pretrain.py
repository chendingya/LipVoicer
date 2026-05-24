# Adapted from inference_full_test_split.py for pretrain dataset
# Supports sharding and on-the-fly lipreading for text guidance

import json
import os
import subprocess
import time
import warnings
import hashlib
warnings.filterwarnings("ignore")

from functools import partial
import multiprocessing as mp

import soundfile as sf
import matplotlib.image
import numpy as np
import torch
import torch.nn as nn
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from models.model_builder import ModelBuilder
from models.audiovisual_model import AudioVisualModel
import ASR.asr_models as asr_models
from dataloaders.stft import denormalise_mel
from hifi_gan.generator import Generator as Vocoder
from hifi_gan import utils as vocoder_utils
from hifi_gan.env import AttrDict
from dataloaders.video_reader import VideoReader

from utils import find_max_epoch, print_size, calc_diffusion_hyperparams, local_directory
from inference_pre_cropped import sampling, get_mouthroi_transform, get_face_image_transform, load_frame
from mouthroi_processing.pipelines.pipeline import InferencePipeline

def predict_text_efficient(video_filename: str, pipeline: InferencePipeline) -> str:
    import cv2
    import numpy as np
    # 确保 25fps
    cap = cv2.VideoCapture(video_filename)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    curr_video = video_filename
    if abs(fps - 25) > 0.1:
        video_filename25 = video_filename.replace('.mp4', '_25fps.mp4')
        subprocess.call(f"ffmpeg -y -i {video_filename} -filter:v fps=fps=25 {video_filename25}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        curr_video = video_filename25

    # 直接加载视频为帧序列 (T, H, W, C)
    video_rgb = pipeline.dataloader.load_video(curr_video)

    # 转为灰度，得到形状 (T, H, W)
    if video_rgb.ndim == 4 and video_rgb.shape[-1] == 3:
        gray_list = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in video_rgb]
        video_gray = np.stack(gray_list, axis=0)
    elif video_rgb.ndim == 3:
        video_gray = video_rgb
    else:
        video_gray = np.squeeze(video_rgb)

    video_tensor = torch.tensor(video_gray)
    video_transformed = pipeline.dataloader.video_transform(video_tensor)
    transcript = pipeline.model.infer(video_transformed).lower()

    if curr_video != video_filename and os.path.exists(curr_video):
        os.remove(curr_video)

    return transcript

def find_mp4s(src_root: str):
    for root, _, files in os.walk(src_root):
        for fn in files:
            if fn.lower().endswith('.mp4'):
                yield os.path.join(root, fn)

@torch.no_grad()
def generate(
        rank,
        diffusion_cfg,
        model_cfg,
        dataset_cfg,
        ckpt_path,
        w_video=2,
        w_asr=1.5,
        asr_start=270,
        save_dir=None,
        num_shards=1,
        shard_id=0,
        **kwargs
    ):

    if rank is not None:
        print(f"rank {rank} {torch.cuda.device_count()} GPUs")
        torch.cuda.set_device(rank % torch.cuda.device_count())

    # map diffusion hyperparameters to gpu
    diffusion_hyperparams  = calc_diffusion_hyperparams(**diffusion_cfg, fast=True)
    for k in diffusion_hyperparams:
        if isinstance(diffusion_hyperparams[k], torch.Tensor):
            diffusion_hyperparams[k] = diffusion_hyperparams[k].cuda()

    # predefine MelGen model
    builder = ModelBuilder()
    net_lipreading = builder.build_lipreadingnet()
    net_facial = builder.build_facial(fc_out=128, with_fc=True)
    net_diffwave = builder.build_diffwave_model(model_cfg)
    net = AudioVisualModel((net_lipreading, net_facial, net_diffwave)).cuda()
    print_size(net)
    net.eval()

    # load checkpoint
    try:
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        net.load_state_dict(checkpoint['model_state_dict'])
        print(f'Successfully loaded MelGen checkpoint from {ckpt_path}')
    except:
        raise Exception(f'No valid model found at {ckpt_path}')

    if save_dir is None:
        save_dir = os.getcwd()
    
    # Determine dataset name and source root
    # For pretrain, we assume the user passes the pretrain dir in dataset_cfg.videos_dir or similar
    src_root = dataset_cfg.get('pretrain_dir', dataset_cfg.videos_dir)
    if 'LRS2' in src_root or 'lrs2' in src_root:
        ds_name = 'LRS2'
    else:
        ds_name = 'LRS3'
    
    print('Loading ASR, tokenizer and decoder')
    asr_guidance_net, tokenizer, decoder = asr_models.get_models(ds_name)

    # HiFi-GAN
    print('Load HiFi-GAN')
    config_file = 'hifi_gan/config.json'
    with open(config_file) as f:
        data = f.read()
    json_config = json.loads(data)
    h = AttrDict(json_config)
    vocoder = Vocoder(h).cuda()
    checkpoint_file = 'hifi_gan/g_02400000'
    state_dict_g = vocoder_utils.load_checkpoint(checkpoint_file, 'cuda')
    vocoder.load_state_dict(state_dict_g['generator'])
    vocoder.eval()
    vocoder.remove_weight_norm()

    # Load Lipreading Pipeline (for text guidance)
    print("Loading Lipreading pipeline...")
    asr_config = "mouthroi_processing/configs/LRS3_V_WER19.1.ini"
    lipreading_pipeline = InferencePipeline(asr_config, device=f'cuda:{rank % torch.cuda.device_count()}', detector='retinaface', face_track=False)

    # Scan files
    print(f"Scanning {src_root}...")
    all_videos = sorted(list(find_mp4s(src_root)))
    
    # Sharding logic
    def get_shard(path):
        rel = os.path.relpath(path, src_root)
        h = hashlib.md5(rel.encode('utf-8')).hexdigest()
        return int(h[:8], 16) % num_shards

    shard_videos = [v for v in all_videos if get_shard(v) == shard_id]
    print(f"Shard {shard_id}/{num_shards}: {len(shard_videos)} videos out of {len(all_videos)}")

    guidance_dir_name = f'w1={w_video}_w2={w_asr}_asr_start={asr_start}'
    _output_directory = os.path.join(save_dir, ds_name, guidance_dir_name)
    os.makedirs(_output_directory, exist_ok=True)
    print("saving to output directory", _output_directory)

    mouthroi_transform = get_mouthroi_transform()
    face_image_transform = get_face_image_transform()

    for video_path in tqdm(shard_videos, desc=f"Shard {shard_id}"):
        rel_path = os.path.relpath(video_path, src_root)
        video_id = os.path.splitext(rel_path)[0]
        
        target_wav = os.path.join(_output_directory, video_id + '.wav')
        if os.path.exists(target_wav):
            continue

        try:
            # 1. Predict text on the fly
            text = predict_text_efficient(video_path, lipreading_pipeline)
            
            if not text or len(text.strip()) == 0:
                continue

            # 2. Load inputs
            video_reader = VideoReader(video_path, 1)
            start_pts, time_base, total_num_frames = video_reader._compute_video_stats()
            video_frames = video_reader.read_video_only(start_pts, total_num_frames)
            mouthroi = np.array([frame.to_ndarray() for frame in video_frames])
            mouthroi = mouthroi_transform(mouthroi)
            mouthroi = torch.tensor(mouthroi, dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()

            face_image = load_frame(video_path)
            face_image = face_image_transform(face_image)
            face_image = face_image.unsqueeze(0).float().cuda()

            # 3. Inference
            melspec = sampling(net, 
                            diffusion_hyperparams,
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

            # 4. Save and Vocode
            video_dir = os.path.dirname(video_id)
            if video_dir:
                os.makedirs(os.path.join(_output_directory, video_dir), exist_ok=True)
            
            audio = vocoder(melspec)
            audio = audio.squeeze()
            audio = audio / 1.1 / audio.abs().max()
            audio = audio.cpu().numpy()
            sf.write(target_wav, audio, 16000)

            # attach audio to video
            subprocess.call(f"ffmpeg -y -i {video_path} \
                        -i {target_wav} \
                        -c:v copy -map 0:v:0 -map 1:a:0 \
                        {os.path.join(_output_directory, video_id + '.mp4')}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # save text
            with open(os.path.join(_output_directory, video_id + '.txt'), 'w') as f:
                f.write(text)

        except Exception as e:
            print(f"Error processing {video_id}: {e}")
            continue
        
    return


@hydra.main(version_base=None, config_path="configs/", config_name="config")
def main(cfg: DictConfig) -> None:
    # Add sharding params to config if not present
    OmegaConf.set_struct(cfg, False)
    if 'num_shards' not in cfg.generate:
        cfg.generate.num_shards = 1
    if 'shard_id' not in cfg.generate:
        cfg.generate.shard_id = 0

    print(OmegaConf.to_yaml(cfg))

    generate(0,
        diffusion_cfg=cfg.diffusion,
        model_cfg=cfg.melgen,
        dataset_cfg=cfg.dataset,
        **cfg.generate,
    )

if __name__ == "__main__":
    main()
