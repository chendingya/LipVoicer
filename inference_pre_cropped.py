import json
import os
import random
import subprocess
import time
import warnings
import sys

from dataloaders.video_reader import VideoReader
warnings.filterwarnings("ignore")

from functools import partial
import multiprocessing as mp

from PIL import Image
import soundfile as sf
import numpy as np
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from models.model_builder import ModelBuilder
from models.audiovisual_model import AudioVisualModel
import ASR.asr_models as asr_models
from dataloaders.dataset_lipvoicer import LipVoicerDataset
from dataloaders.stft import denormalise_mel
import torchvision.transforms as transforms
from dataloaders.lipreading_utils import *
from hifi_gan.generator import Generator as Vocoder
from hifi_gan import utils as vocoder_utils
from hifi_gan.env import AttrDict
from mouthroi_processing.pipelines.pipeline import InferencePipeline

from utils import print_size, calc_diffusion_hyperparams, local_directory, find_max_epoch


def get_mouthroi_transform():
    # -- 视频流的预处理
    # -- LRW 配置
    crop_size = (88, 88)
    (mean, std) = (0.421, 0.165)
    preprocessing = Compose([
                            Normalize( 0.0,255.0 ),
                            CenterCrop(crop_size),
                            Normalize(mean, std) ])
    return preprocessing


def get_face_image_transform():
    # 标准化处理
    normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
    )
    # 视觉变换列表，确保输出尺寸为224x224
    vision_transform_list = [transforms.Resize((224, 224)), transforms.ToTensor(), normalize]
    vision_transform = transforms.Compose(vision_transform_list)
    return vision_transform


def load_frame(clip_path):
        # 视频读取器
        video_reader = VideoReader(clip_path, 1)
        start_pts, time_base, total_num_frames = video_reader._compute_video_stats()
        end_frame_index = total_num_frames - 1
        if end_frame_index < 0:
            clip = video_reader.read_video_only(start_pts, 1)
        else:
            clip = video_reader.read_video_only(random.randint(0, end_frame_index) * time_base, 1)
        # 对于预裁剪的视频，我们从中取一帧作为 face_image 占位符（显式转为RGB）
        frame = Image.fromarray(np.uint8(clip[0].to_rgb().to_ndarray())).convert('RGB')
        return frame


def predict_text_from_mouthroi(video_filename: str, output_directory: str) -> str:
    """对已裁剪好的嘴部视频进行唇读，返回预测文本。
    - 不再做人脸检测/裁剪，直接加载视频帧，转灰度，做同样的 VideoTransform，然后调用 AVSR.infer。
    - 若视频帧率非 25Hz，则先转换为 25Hz（与 crop_and_infer 保持一致）。
    """
    import cv2

    # 确保 25fps
    fps = cv2.VideoCapture(video_filename).get(cv2.CAP_PROP_FPS)
    if fps != 25:
        video_filename25 = video_filename.replace('.mp4', '25fps.mp4')
        print('将视频帧率转换为 25Hz')
        os.system(f"ffmpeg -y -i {video_filename} -filter:v fps=fps=25 {video_filename25}")
        os.system(f"mv {video_filename25} {video_filename}")

    # 构建推理流水线（与 crop_and_infer 相同配置）
    config_filename = "mouthroi_processing/configs/LRS3_V_WER19.1.ini"
    pipeline = InferencePipeline(config_filename, device='cuda', detector='retinaface', face_track=False)

    # 直接加载视频为帧序列 (T, H, W, C)
    video_rgb = pipeline.dataloader.load_video(video_filename)

    # 转为灰度，得到形状 (T, H, W)
    if video_rgb.ndim == 4 and video_rgb.shape[-1] == 3:
        # RGB -> Gray，按 OpenCV 公式
        gray_list = []
        for f in video_rgb:
            gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
            gray_list.append(gray)
        video_gray = np.stack(gray_list, axis=0)
    elif video_rgb.ndim == 3:
        video_gray = video_rgb  # 已经是 (T, H, W)
    else:
        # 兜底：尝试 squeeze 最后通道
        video_gray = np.squeeze(video_rgb)

    # 与 crop_and_infer 一致的变换流程
    video_tensor = torch.tensor(video_gray)
    video_transformed = pipeline.dataloader.video_transform(video_tensor)

    print('对预裁剪视频执行唇读（不做再次裁剪）')
    transcript = pipeline.model.infer(video_transformed).lower()

    # 保存预测文本，便于复现/排查
    try:
        os.makedirs(output_directory, exist_ok=True)
        with open(os.path.join(output_directory, 'lipreading_prediction.txt'), 'w') as f:
            f.write(transcript)
    except Exception:
        pass

    return transcript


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
    根据 p(x_0|x_T) = \prod_{t=1}^T p_{\theta}(x_{t-1}|x_t) 执行完整的采样步骤

    参数:
    net (torch network):            模型
    diffusion_hyperparams (dict):   由 calc_diffusion_hyperparams 返回的扩散超参数字典
                                    注意，张量需要是 cuda 张量

    返回:
    生成的 melspec(s) 为 torch.tensor, 形状为 size
    """

    _dh = diffusion_hyperparams
    T, Alpha, Alpha_bar, Sigma = _dh["T"], _dh["Alpha"], _dh["Alpha_bar"], _dh["Sigma"]
    assert len(Alpha) == T
    assert len(Alpha_bar) == T
    assert len(Sigma) == T

    # 对文本进行标记化
    if asr_guidance_net is not None and guidance_text is not None and len(guidance_text) > 0:
        text_tokens = torch.LongTensor(tokenizer.encode(guidance_text))
        text_tokens = text_tokens.unsqueeze(0).cuda()
    else:
        # 处理文本为空或 None 的情况
        text_tokens = None


    mouthroi, face_image = condition
    # 确保初始噪声x的数据类型为float32并移动到GPU
    x = torch.normal(0, 1, size=(mouthroi.shape[0], 80, mouthroi.shape[2]*4)).cuda().float()
    with torch.no_grad():
        for t in tqdm(range(T-1, -1, -1)):
            diffusion_steps = (t * torch.ones((x.shape[0], 1))).cuda()  # 使用相应的反向步骤
            epsilon_theta = net(x, mouthroi, face_image, diffusion_steps, cond_drop_prob=0)   # 根据 \epsilon_\theta 预测 \epsilon
            epsilon_theta_uncond = net(x, mouthroi, face_image, diffusion_steps, cond_drop_prob=1)
            epsilon_theta = (1+w_video) * epsilon_theta - w_video * epsilon_theta_uncond
            
            # 如果有 asr 引导且当前步骤小于等于 asr_start 且有文本标记
            if asr_guidance_net is not None and t <= asr_start and text_tokens is not None:
                with torch.enable_grad():
                    length_input = torch.tensor([x.shape[2]]).cuda()
                    inputs = x.detach().requires_grad_(True), length_input
                    targets = text_tokens, torch.tensor([text_tokens.shape[1]]).cuda()
                    asr_guidance_net.device = torch.device("cuda")
                    batch_losses = asr_guidance_net.forward_model(inputs, diffusion_steps, targets, compute_metrics=True, verbose=0)[0]
                    asr_grad = torch.autograd.grad(batch_losses["loss"], inputs[0])[0]
                    asr_guidance_net.device = torch.device("cpu")
                grad_normaliser = torch.norm(epsilon_theta / torch.sqrt(1 - Alpha_bar[t])) / torch.norm(asr_grad)
                epsilon_theta = epsilon_theta + torch.sqrt(1 - Alpha_bar[t]) * w_asr * grad_normaliser * asr_grad

            # 将 x_{t-1} 更新为 \mu_\theta(x_t)
            x = (x - (1-Alpha[t])/torch.sqrt(1-Alpha_bar[t]) * epsilon_theta) / torch.sqrt(Alpha[t])
            if t > 0:
                # 给 x_{t-1} 添加方差项
                x = x + Sigma[t] * torch.normal(0, 1, size=x.shape).cuda()
            # x = x.clip(-1, 1.5)
            
            # 每10步打印一次ASR预测结果
            if t % 10 == 0:
                if asr_guidance_net is not None and t <= asr_start and text_tokens is not None:
                    inputs = x, length_input
                    outputs_ao = asr_guidance_net(inputs, diffusion_steps)["outputs"]
                    preds_ao = decoder(outputs_ao)[0]
                    print(preds_ao)

    return x


@torch.no_grad()
def generate(
        generate_cfg,
        diffusion_cfg,
        model_cfg,
        **kwargs
    ):

    torch.cuda.set_device(0)

    # 将扩散超参数映射到GPU
    diffusion_hyperparams  = calc_diffusion_hyperparams(**diffusion_cfg, fast=True)  # 所有扩散超参数的字典

    # 构建 MelGen 模型
    builder = ModelBuilder()
    net_lipreading = builder.build_lipreadingnet()
    net_facial = builder.build_facial(fc_out=128, with_fc=True)
    net_diffwave = builder.build_diffwave_model(model_cfg)
    net = AudioVisualModel((net_lipreading, net_facial, net_diffwave)).cuda()
    print_size(net)
    net.eval()

    # 加载预训练的 MelGen 模型
    try:
        checkpoint = torch.load(generate_cfg['ckpt_path'], map_location='cpu')
        net.load_state_dict(checkpoint['model_state_dict'])
        print('成功加载 MelGen 检查点')
    except:
        raise Exception('未找到有效模型')

    video_filename = generate_cfg['video_path']
    output_directory = video_filename.split('/')[-1].replace('.mp4', '')
    if generate_cfg['save_dir']:
        save_dir = generate_cfg['save_dir']
    else:
        save_dir = os.getcwd()
    output_directory = os.path.join(save_dir, output_directory)
    if not os.path.isdir(output_directory):
        os.makedirs(output_directory)
        os.chmod(output_directory, 0o775)
    print("保存到输出目录", output_directory)

    print('加载 ASR、分词器和解码器')
    asr_guidance_net, tokenizer, decoder = asr_models.get_models('LRS3')
    
    w_video = generate_cfg['w_video']
    w_asr = generate_cfg['w_asr']
    asr_start = generate_cfg['asr_start']
    guidance_dir_name = f"w1={w_video}"
    guidance_dir_name += f"_w2={w_asr}_asr_start={asr_start}"
    output_directory_with_guidance = os.path.join(output_directory, guidance_dir_name)
    os.makedirs(output_directory_with_guidance, exist_ok=True)
    print("保存到输出目录", output_directory_with_guidance)

    # 对预裁剪视频执行唇读（不使用 GT，不再重复裁剪）；若无文本则视为失败并提前返回
    text = ""
    try:
        text = predict_text_from_mouthroi(generate_cfg["video_path"], output_directory)
        print(f"唇读成功，文本长度: {len(text)}")
    except Exception as e:
        print(f"对预裁剪视频执行唇读失败: {e}")
        import traceback
        traceback.print_exc()
        text = ""

    print(f"唇读文本: '{text}'")
    if text is None or len(text.strip()) == 0:
        print("未获取到有效文本，按失败处理并退出。")
        return False

    # 由于视频已经裁剪，我们直接将其作为 mouthroi 加载
    print("将预裁剪视频作为 mouthroi 加载")
    video_reader = VideoReader(video_filename, 1)
    start_pts, time_base, total_num_frames = video_reader._compute_video_stats()
    video_frames = video_reader.read_video_only(start_pts, total_num_frames)
    mouthroi = np.array([frame.to_ndarray() for frame in video_frames])

    mouthroi_transform = get_mouthroi_transform()
    mouthroi = mouthroi_transform(mouthroi)
    # 转换为PyTorch张量并确保数据类型为float32，然后增加维度并移动到GPU
    mouthroi = torch.tensor(mouthroi, dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()
    
    # 对于 face_image，我们从输入视频中随机抽取一帧作为占位符
    face_image_transform = get_face_image_transform()
    face_image = load_frame(video_filename)
    face_image = face_image_transform(face_image)
    # 确保face_image数据类型为float32，并移动到GPU
    face_image = face_image.unsqueeze(0).float().cuda()

    # 推理
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()

    print('生成梅尔频谱图')
    melspec = sampling(net, 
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
    end.record()
    torch.cuda.synchronize()
    print('在 {} 秒内生成了 melspec'.format(int(start.elapsed_time(end)/1000)))

    # 保存 melspec
    video_name = video_filename.split('/')[-1].replace(".mp4", "")
    torch.save(melspec.squeeze(0).cpu(), os.path.join(output_directory_with_guidance, video_name + '.wav.spec'))
    
    # 从 melspec 生成音频
    # HiFi-GAN
    print('加载 HiFi-GAN')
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
    
    print('正在进行语音合成')
    audio = vocoder(melspec)
    audio = audio.squeeze()
    audio = audio / 1.1 / audio.abs().max()
    audio = audio.cpu().numpy()
    sf.write(os.path.join(output_directory_with_guidance, video_name + '.wav'), audio, 16000)

    # 将音频附加到视频
    subprocess.call(f"ffmpeg -y -i {video_filename} \
                -i {os.path.join(output_directory_with_guidance, video_name + '.wav')} \
                -c:v copy -map 0:v:0 -map 1:a:0 \
                {os.path.join(output_directory_with_guidance, video_name + '.mp4')}", shell=True)
        
    return True


@hydra.main(version_base=None, config_path="configs/", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.set_struct(cfg, False)  # 允许写入键

    success = generate(
            generate_cfg=cfg.generate,
            diffusion_cfg=cfg.diffusion,
            model_cfg=cfg.melgen,
    )
    # 若未获取有效文本则以非零退出码结束，供批处理脚本判定失败
    sys.exit(0 if success else 2)


if __name__ == "__main__":
    main()