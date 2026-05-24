# LipVoicer 项目详细解读

这份文档面向“需要一边读代码一边理解系统”的场景，重点说明 LipVoicer 的目标、模型结构、算法原理、训练与推理流程，并尽量把结论落到具体代码位置上，方便直接对照实现。

## 1. 项目一句话概述

LipVoicer 是一个从无声说话视频生成语音的系统。它不是简单地把视频直接映射到波形，而是拆成三层能力：

1. 从嘴唇运动中提取时序视觉表征。
2. 用条件扩散模型生成梅尔频谱图。
3. 用 HiFi-GAN 把梅尔频谱图还原成最终音频。

与很多 lip-to-speech 系统不同，LipVoicer 还额外引入了一条“文本语义引导”路径：

1. 先通过唇读模型得到文本。
2. 再把这个文本送给 ASR 分类器。
3. 在扩散采样过程中利用 ASR 损失对当前梅尔频谱的梯度进行引导。

这也是论文标题里 Guided by Lip Reading 的核心含义。

代码入口可以先看这几处：

- 总体说明与使用方式：[README.md](README.md)
- 训练入口：[train_melgen.py](train_melgen.py#L46)
- 测试集推理入口：[inference_full_test_split.py](inference_full_test_split.py#L117)
- 预训练集/在线唇读推理入口：[inference_pretrain.py](inference_pretrain.py#L78)
- 配置文件：[configs/config.yaml](configs/config.yaml)

## 2. 项目整体架构

### 2.1 系统级流程图

```mermaid
graph TD
    A[输入无声视频] --> B[提取 mouth ROI 序列]
    A --> C[抽取一帧 face image]
    B --> D[唇读特征编码器]
    C --> E[身份特征编码器]
    D --> F[视觉条件拼接]
    E --> F
    F --> G[MelGen 条件扩散模型]
    H[唇读得到的文本] --> I[ASR 引导器]
    G --> J[迭代去噪生成 mel]
    I --> J
    J --> K[HiFi-GAN 声码器]
    K --> L[输出 wav]
    L --> M[ffmpeg 合成带音频视频]
```

### 2.2 代码中的模块组织

- 视觉条件构建器：[models/model_builder.py](models/model_builder.py#L22)
- 多模态主模型：[models/audiovisual_model.py](models/audiovisual_model.py#L13)
- 条件 WaveNet 扩散骨干：[models/wavenet.py](models/wavenet.py#L171)
- 数据集与预处理：[dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L38)
- 扩散超参数计算：[utils.py](utils.py#L151)
- ASR 引导模型装载：[ASR/asr_models.py](ASR/asr_models.py#L5)

## 3. 核心思想

LipVoicer 的核心不是“直接从视频回归音频”，而是把问题拆成更可控的生成链路。

### 3.1 为什么先生成 mel，再生成波形

波形空间太高维，直接从视频生成波形难度很高。LipVoicer 先生成 80 维梅尔频谱，再通过声码器恢复语音。这样做有两个直接收益：

1. 频谱比波形更稳定，更适合扩散模型建模。
2. 语音细节重建可以交给专门训练好的 HiFi-GAN 处理。

这一点能从配置看到：模型输入输出通道都设为 80，对应 mel 频带数，见 [configs/config.yaml](configs/config.yaml#L2) 到 [configs/config.yaml](configs/config.yaml#L11)。

### 3.2 为什么需要两条视觉分支

系统把视频条件拆成两部分：

1. 嘴唇局部运动，负责“说了什么”。
2. 人脸身份外观，负责“谁在说”。

这两部分在 [models/audiovisual_model.py](models/audiovisual_model.py#L39) 到 [models/audiovisual_model.py](models/audiovisual_model.py#L50) 被分别编码后拼接，再送入扩散网络。

这种拆分很合理：

1. mouth ROI 的时序变化提供发音动作信息。
2. face image 的静态特征提供说话人 identity 信息，例如音色相关线索。

### 3.3 为什么还要加文本引导

只靠视觉条件，模型虽然能学到发音趋势，但语义上仍可能模糊，尤其是同唇异音、相似口型等情况。LipVoicer 的做法是：

1. 先通过唇读模型得到一句文本。
2. 把生成中的 mel 送入一个 ASR 模型。
3. 如果 ASR 不容易把它识别成目标文本，就根据 ASR loss 对 mel 的梯度来修正扩散去噪方向。

对应实现就在 [inference_full_test_split.py](inference_full_test_split.py#L82) 到 [inference_full_test_split.py](inference_full_test_split.py#L101)。

## 4. 模型结构详解

## 4.1 构建器 ModelBuilder

ModelBuilder 负责把三个子网络装起来：

1. 唇读分支 `build_lipreadingnet`：[models/model_builder.py](models/model_builder.py#L29)
2. 人脸分支 `build_facial`：[models/model_builder.py](models/model_builder.py#L22)
3. 扩散骨干 `build_diffwave_model`：[models/model_builder.py](models/model_builder.py#L47)

它本身不做推理，只负责把模块实例化，所以阅读主模型前先看这里会更清楚。

## 4.2 多模态主模型 AudioVisualModel

主模型定义在 [models/audiovisual_model.py](models/audiovisual_model.py#L13)。它的 forward 输入是：

1. 当前扩散状态下的 mel 频谱 `melspec`
2. 嘴唇视频张量 `mouthroi`
3. 人脸图像 `face_image`
4. 扩散步 `diffusion_steps`
5. 条件丢弃概率 `cond_drop_prob`

### 4.2.1 条件丢弃与 classifier-free guidance

在 [models/audiovisual_model.py](models/audiovisual_model.py#L23) 到 [models/audiovisual_model.py](models/audiovisual_model.py#L37)，模型预先注册了 `mouthroi_null` 和 `face_null` 两个空条件 token。训练或采样时可以通过 `cond_drop_prob` 随机把真实条件替换成空条件。

这一步的目的，是让同一个网络同时学会：

1. 有条件预测噪声。
2. 无条件预测噪声。

这样采样时就能做 classifier-free guidance：

$$
\hat\epsilon = (1 + w_{video}) \epsilon_{cond} - w_{video} \epsilon_{uncond}
$$

对应代码是 [inference_full_test_split.py](inference_full_test_split.py#L82) 到 [inference_full_test_split.py](inference_full_test_split.py#L87)。

### 4.2.2 视觉条件的拼接方式

在 [models/audiovisual_model.py](models/audiovisual_model.py#L39) 到 [models/audiovisual_model.py](models/audiovisual_model.py#L48)：

1. `net_lipreading(_mouthroi)` 产出时序 lipreading feature。
2. `net_facial(_face_image)` 产出静态 identity feature。
3. identity feature 被沿时间维 repeat 到与 lipreading feature 等长。
4. 两者在通道维拼接，形成最终 visual feature。

从构建参数可以看出：

1. face 分支输出 128 维，见 [train_melgen.py](train_melgen.py#L81)
2. lipreading 分支输出 512 维左右的时序特征。
3. 拼接后条件维度为 640，这个值写死在 [models/model_builder.py](models/model_builder.py#L48)。

## 4.3 唇读分支 Lipreading

唇读网络定义在 [models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L80)。它不是直接输出词，而是被设置成 `extract_feats=True` 来提取中间视觉语音特征。

### 4.3.1 结构拆解

唇读网络可以看成三段：

1. 3D 前端卷积：建模短时空局部模式。
2. 2D ResNet 主干：逐帧提取空间高级特征。
3. TCN：沿时间维建模长程时序依赖。

对应位置：

- 3D frontend：[models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L99)
- ResNet trunk：[models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L87)
- TCN 头部：[models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L105)

### 4.3.2 forward 流程

在 [models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L118) 到 [models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L131)：

1. 输入形状为 `B x C x T x H x W`。
2. 先经过 3D 卷积提取时空局部表征。
3. 用 `threeD_to_2D_tensor` 把时间维展开成逐帧 2D 处理。
4. 经 ResNet 抽取每帧视觉特征。
5. 再恢复成 `B x T x C` 的时序序列。
6. 最后送入 TCN 得到时序特征。

### 4.3.3 TCN 的作用

TCN 定义在 [models/lipreading_models/tcn.py](models/lipreading_models/tcn.py)。它使用指数膨胀卷积建模长时依赖。对 lipreading 任务来说，这种结构比只看局部帧更适合捕捉音节和词级别的口型变化。

如果看实现，关键点在：

1. 每层 dilation 指数增长：[models/lipreading_models/tcn.py](models/lipreading_models/tcn.py#L132) 到 [models/lipreading_models/tcn.py](models/lipreading_models/tcn.py#L140)
2. 每个 block 都是残差结构：[models/lipreading_models/tcn.py](models/lipreading_models/tcn.py#L150) 到 [models/lipreading_models/tcn.py](models/lipreading_models/tcn.py#L244)

### 4.3.4 一个简化示意图

```mermaid
graph LR
    A[mouth ROI sequence<br/>B x 1 x T x 88 x 88] --> B[3D Conv Frontend]
    B --> C[逐帧 2D ResNet]
    C --> D[TCN 时序建模]
    D --> E[lipreading feature<br/>B x C x 1 x T]
```

## 4.4 人脸分支 Resnet18

人脸分支定义在 [models/face_model.py](models/face_model.py#L24)。这里不是直接用 torchvision 原始 ResNet18 做分类，而是去掉末端分类层，把它当成特征提取器。

它的作用不是识别词，而是编码说话人身份和静态面部属性。forward 后输出的张量形状是 `B x C x 1 x 1`，随后会在 [models/audiovisual_model.py](models/audiovisual_model.py#L46) 沿时间维复制。

## 4.5 扩散骨干 WaveNet

扩散网络定义在 [models/wavenet.py](models/wavenet.py#L171)。虽然文件名是 WaveNet，但这里的职责不是直接合成波形，而是作为扩散网络中的噪声预测器 $\epsilon_\theta$。

### 4.5.1 网络组成

可分成三段：

1. 输入投影 `init_conv`：[models/wavenet.py](models/wavenet.py#L186)
2. 多层扩张残差组 `Residual_group`：[models/wavenet.py](models/wavenet.py#L125)
3. 输出投影 `final_conv`：[models/wavenet.py](models/wavenet.py#L200)

### 4.5.2 单个残差块做了什么

单个残差块定义在 [models/wavenet.py](models/wavenet.py#L45)。内部有四个关键操作：

1. 把 diffusion step embedding 加到主分支上：[models/wavenet.py](models/wavenet.py#L89)
2. 做一次 dilated conv：[models/wavenet.py](models/wavenet.py#L95)
3. 把视觉条件作为局部条件加进去：[models/wavenet.py](models/wavenet.py#L98)
4. 用 gated tanh-sigmoid 产生残差和 skip：[models/wavenet.py](models/wavenet.py#L114)

注意这里虽然变量名仍叫 `mel_spec`，但实际传入的是 `visual_feature`。这点可以从 [models/audiovisual_model.py](models/audiovisual_model.py#L50) 对照 [models/wavenet.py](models/wavenet.py#L83) 看出来。

### 4.5.3 扩散步嵌入

在 `Residual_group` 中，每个时间步 `t` 会先经过正弦式嵌入，再通过两层全连接映射成高维条件，见 [models/wavenet.py](models/wavenet.py#L155) 到 [models/wavenet.py](models/wavenet.py#L158)。

这使网络能够知道“当前正在第几个去噪阶段”，从而学习不同噪声强度下的逆过程。

### 4.5.4 配置参数

默认配置里：

1. `res_channels = 512`
2. `skip_channels = 512`
3. `num_res_layers = 12`
4. `dilation_cycle = 1`

见 [configs/config.yaml](configs/config.yaml#L2) 到 [configs/config.yaml](configs/config.yaml#L11)。

其中 `dilation_cycle = 1` 表示每层 dilation 都是 `2^(n % 1) = 1`，也就是说当前配置下并没有使用经典 WaveNet 那样的指数增长 dilation，而是 12 层普通同尺度残差卷积。这是阅读论文和代码时需要特别注意的一点。

## 5. 扩散算法原理

## 5.1 训练阶段在做什么

训练目标在 [train_melgen.py](train_melgen.py#L180)。流程是标准 DDPM 风格：

1. 从真实 mel 频谱 $x_0$ 出发。
2. 随机采样一个扩散步 $t$。
3. 采样高斯噪声 $z$。
4. 构造带噪样本：

$$
x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t} z
$$

5. 让网络预测噪声 $\epsilon_\theta(x_t, t, cond)$。
6. 用 L1 loss 拟合真实噪声 $z$。

这在代码里对应：

- 采样扩散步：[train_melgen.py](train_melgen.py#L198)
- 采样噪声：[train_melgen.py](train_melgen.py#L199)
- 构造 `x_t`：[train_melgen.py](train_melgen.py#L200)
- 预测噪声：[train_melgen.py](train_melgen.py#L202)
- 计算损失：[train_melgen.py](train_melgen.py#L203)

虽然仓库里有一个自定义 loss 文件 [models/criterion.py](models/criterion.py)，但 MelGen 训练实际使用的是 PyTorch 的 `nn.L1Loss()`，见 [train_melgen.py](train_melgen.py#L85)。

## 5.2 扩散超参数如何计算

扩散相关超参数在 [utils.py](utils.py#L151) 的 `calc_diffusion_hyperparams` 中统一生成，包括：

1. `Beta`
2. `Alpha = 1 - Beta`
3. `Alpha_bar = \prod \alpha_t`
4. `Sigma = \sqrt{\tilde\beta_t}`

默认配置在 [configs/config.yaml](configs/config.yaml#L13) 到 [configs/config.yaml](configs/config.yaml#L16)：

1. `T = 400`
2. `beta_0 = 1e-4`
3. `beta_T = 0.02`

## 5.3 采样阶段在做什么

采样逻辑在 [inference_full_test_split.py](inference_full_test_split.py#L34)。整体是从纯噪声 $x_T$ 开始逐步反推到 $x_0$。

### 5.3.1 初始化

在 [inference_full_test_split.py](inference_full_test_split.py#L73) 到 [inference_full_test_split.py](inference_full_test_split.py#L75)，生成初始高斯噪声：

1. 频带数固定为 80。
2. 时间长度设为 `mouthroi.shape[2] * 4`。

这里隐含着一个设计假设：25 帧视频窗口会对应大约 100 帧 mel 时间步，也就是每个视频帧对应约 4 个 mel 帧。这与数据加载里的对齐逻辑是一致的，见 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L152) 到 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L166)。

### 5.3.2 反向扩散主循环

主循环在 [inference_full_test_split.py](inference_full_test_split.py#L77) 到 [inference_full_test_split.py](inference_full_test_split.py#L104)。每一步包含：

1. 计算当前步 `t`
2. 条件预测 `epsilon_theta`
3. 无条件预测 `epsilon_theta_uncond`
4. 进行 classifier-free guidance
5. 如果满足条件，叠加 ASR guidance
6. 根据 DDPM 公式更新到 `x_{t-1}`
7. 如果 `t > 0`，再加一次采样噪声

更新公式对应实现是 [inference_full_test_split.py](inference_full_test_split.py#L97) 到 [inference_full_test_split.py](inference_full_test_split.py#L101)。

## 6. ASR 文本引导机制

这是整个项目最有辨识度的部分。

## 6.1 ASR 模型是什么

ASR 引导模型通过 [ASR/asr_models.py](ASR/asr_models.py#L5) 加载，主体类是 [ASR/nnet/models_zoo.py](ASR/nnet/models_zoo.py#L69) 的 `AudioEfficientConformerInterCTC`。

这个类有两个关键点：

1. 主干是 `AudioEfficientConformerEncoder`。
2. 额外接收 diffusion step embedding，使 ASR 在不同扩散噪声强度下都能工作。

其 forward 在 [ASR/nnet/models_zoo.py](ASR/nnet/models_zoo.py#L82) 到 [ASR/nnet/models_zoo.py](ASR/nnet/models_zoo.py#L94) 会把 diffusion step 先嵌入，再送入 encoder。

## 6.2 为什么 ASR 能作为分类器

在 classifier guidance 视角下，ASR 模型相当于一个判别器：

1. 输入当前 mel 候选。
2. 输出它对目标文本的匹配程度。
3. 通过 loss 对 mel 求梯度，得到“往哪个方向改，文本更对”。

这一步调用的是模型通用接口 [ASR/nnet/model.py](ASR/nnet/model.py#L257) 的 `forward_model`，它内部会：

1. 执行前向传播。
2. 把 targets 映射到 outputs。
3. 计算 loss。
4. 返回 `batch_losses`。

LipVoicer 在采样里只取其中的 `loss`，然后对输入 mel 求梯度。

## 6.3 ASR guidance 是如何注入扩散的

关键代码在 [inference_full_test_split.py](inference_full_test_split.py#L89) 到 [inference_full_test_split.py](inference_full_test_split.py#L96)。逻辑是：

1. 仅在 `t <= asr_start` 时启用 ASR guidance。
2. 对当前样本 `x` 打开梯度。
3. 计算 ASR loss。
4. 用 `torch.autograd.grad` 得到 `asr_grad`。
5. 根据当前 `epsilon_theta` 的尺度对梯度做归一化。
6. 把归一化梯度加到噪声预测上。

形式上，它是在修正噪声预测：

$$
\epsilon' = \epsilon_{cfg} + \sqrt{1-\bar\alpha_t} \cdot w_{asr} \cdot s_t \cdot \nabla_x \mathcal{L}_{asr}
$$

其中：

1. $\epsilon_{cfg}$ 是视频 classifier-free guidance 后的结果。
2. $s_t$ 是代码里的 `grad_normaliser`。
3. $w_{asr}$ 是文本引导权重。

## 6.4 为什么不是从一开始就启用 ASR guidance

因为在扩散早期，样本几乎是纯噪声，ASR loss 的梯度未必稳定，反而可能干扰生成。所以代码里设置了 `asr_start`，只有采样到较后阶段才开始用文本纠偏。

配置默认值见 [configs/config.yaml](configs/config.yaml#L37) 到 [configs/config.yaml](configs/config.yaml#L43)：

1. `w_video = 2`
2. `w_asr = 1.5`
3. `asr_start = 270`

也就是说总共 400 步里，后 271 个去噪步会受到 ASR 文本引导。

### 6.5 采样阶段的双引导示意图

```mermaid
graph TD
    A[x_t 当前带噪 mel] --> B[MelGen 条件预测 epsilon_cond]
    A --> C[MelGen 无条件预测 epsilon_uncond]
    B --> D[Classifier-Free Guidance 融合]
    C --> D
    A --> E[ASR 计算目标文本 loss]
    E --> F[对 x_t 求梯度]
    D --> G[叠加 ASR guidance]
    F --> G
    G --> H[更新到 x_t-1]
```

## 7. 数据处理与对齐流程

## 7.1 数据集类 LipVoicerDataset

数据集定义在 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L38)。它同时支持 LRS2 和 LRS3，并统一产出训练或测试所需的多模态输入。

### 7.1.1 样本路径映射

在 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L103) 到 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L108)，数据集通过 mouth ROI 文件反推：

1. 对应视频 `.mp4`
2. 对应 mel `.wav.spec`

这意味着项目默认认为三类数据具有严格平行目录结构：

1. 视频目录
2. 嘴部裁剪目录
3. 音频及频谱目录

## 7.2 训练时的数据裁窗

训练时不会整段视频全送入，而是随机截一个固定长度窗口，逻辑在 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L152)。

步骤是：

1. 随机采样起始视频帧 `st_fr`
2. 截取 `videos_window_size` 帧 mouth ROI
3. 根据 `audio_fps / video_fps / hop` 计算音频侧对齐比例
4. 截取对应 mel 子窗口

这里的对齐公式很重要：

$$
vid\_2\_aud = \frac{audio\_fps}{video\_fps \cdot hop}
$$

默认配置下：

1. `audio_fps = 16000`
2. `video_fps = 25`
3. `hop = 160`

所以：

$$
vid\_2\_aud = \frac{16000}{25 \cdot 160} = 4
$$

这就是前面“每帧视频约对应 4 帧 mel”的来源。

## 7.3 图像和 mouth ROI 预处理

### mouth ROI 预处理

在 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L191)：

1. 裁到 `88 x 88`
2. 训练时做随机裁剪和水平翻转
3. 用 `mean=0.421, std=0.165` 标准化

### face image 预处理

在 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L210)：

1. resize 到 224
2. 转 tensor
3. 使用 ImageNet 均值方差归一化

### face image 的来源

face image 不是整段视频都用，而是随机取一帧，见 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L169)。

这说明 identity 分支被设计成“静态说话人表示”，而不是时序分支。

## 8. 训练流程

训练主入口在 [train_melgen.py](train_melgen.py#L46)。

### 8.1 训练主流程

```mermaid
graph TD
    A[读取配置] --> B[构建数据加载器]
    B --> C[构建 lipreading + facial + diffwave]
    C --> D[组合成 AudioVisualModel]
    D --> E[从真实 mel 采样扩散步 t]
    E --> F[构造 x_t]
    F --> G[预测噪声 epsilon_theta]
    G --> H[L1 loss 对真实噪声 z]
    H --> I[反向传播更新]
    I --> J[周期性保存 checkpoint]
    J --> K[周期性生成样例做可视化]
```

### 8.2 训练脚本具体做了什么

在 [train_melgen.py](train_melgen.py#L71) 到 [train_melgen.py](train_melgen.py#L83)：

1. 计算扩散超参数。
2. 构建数据加载器。
3. 构建三分支网络。
4. 组合成 `AudioVisualModel`。

在 [train_melgen.py](train_melgen.py#L88) 到 [train_melgen.py](train_melgen.py#L104)：

1. 创建 Adam 优化器。
2. 如果有 checkpoint，则恢复模型与优化器状态。

在 [train_melgen.py](train_melgen.py#L118) 到 [train_melgen.py](train_melgen.py#L165)：

1. 遍历 batch。
2. 调用 `training_loss`。
3. 反向传播。
4. 周期性打印 loss。
5. 周期性保存 checkpoint。
6. 周期性生成样例并写 TensorBoard。

### 8.3 训练输出目录如何组织

实验目录由 [utils.py](utils.py#L97) 的 `local_directory` 统一拼接，格式大致是：

1. 模型名
2. 扩散步数和 beta 上界
3. checkpoint 子目录

配置默认 checkpoint 路径也体现了这一点，见 [configs/config.yaml](configs/config.yaml#L37)。

## 9. 推理流程

项目里有两条主要推理路径。

## 9.1 路径一：测试集批量推理

入口在 [inference_full_test_split.py](inference_full_test_split.py#L117)。适合已经有：

1. mouth ROI
2. face image 可直接从视频抽取
3. lipread 文本文件

脚本会：

1. 加载 MelGen 权重。
2. 加载 ASR guidance 模型。
3. 加载 HiFi-GAN。
4. 遍历测试集。
5. 从 `lipread_text_dir` 读取文本。
6. 调用 `sampling` 生成 mel。
7. 用声码器生成 wav。
8. 用 ffmpeg 合成带音频视频。

关键位置：

- 加载 MelGen：[inference_full_test_split.py](inference_full_test_split.py#L144)
- 加载 ASR：[inference_full_test_split.py](inference_full_test_split.py#L163)
- 加载 HiFi-GAN：[inference_full_test_split.py](inference_full_test_split.py#L167)
- 生成 mel：[inference_full_test_split.py](inference_full_test_split.py#L201)
- 声码恢复：[inference_full_test_split.py](inference_full_test_split.py#L215)

## 9.2 路径二：在线唇读后再生成

入口在 [inference_pretrain.py](inference_pretrain.py#L78)。它比上一条路径多了一步“先从原视频在线预测文本”。

文本预测函数是 [inference_pretrain.py](inference_pretrain.py#L36) 的 `predict_text_efficient`。它会：

1. 检查输入视频是否为 25 fps。
2. 不是则用 ffmpeg 转成 25 fps。
3. 调用 `InferencePipeline` 读取视频并做唇读。
4. 得到 transcript。

这条路径更接近真实部署流程，因为不依赖预先准备好的 lipread 文本。

## 9.3 推理端的完整数据流

```mermaid
graph LR
    A[原始 mp4] --> B[提取 mouth ROI / face image]
    A --> C[唇读 pipeline 预测文本]
    B --> D[MelGen sampling]
    C --> E[ASR guidance]
    E --> D
    D --> F[生成 mel]
    F --> G[HiFi-GAN]
    G --> H[wav]
    A --> I[ffmpeg]
    H --> I
    I --> J[带音频 mp4]
```

## 10. 配置参数应该怎么理解

配置集中在 [configs/config.yaml](configs/config.yaml)。建议优先关注以下几组参数。

### 10.1 MelGen 结构参数

- `in_channels/out_channels=80`：mel 频带数。
- `res_channels=512`：主干通道数。
- `skip_channels=512`：skip 分支通道数。
- `num_res_layers=12`：残差层数。

### 10.2 扩散参数

- `T=400`：总扩散步数。
- `beta_0=0.0001`：起始噪声强度。
- `beta_T=0.02`：末端噪声强度。

### 10.3 数据参数

- `videos_window_size=25`：训练窗口长度为 25 帧，大约 1 秒。
- `audio_stft_hop=160`：16k 采样率下，hop 约为 10 ms。

### 10.4 推理引导参数

- `w_video`：视觉 CFG 强度。
- `w_asr`：文本 ASR guidance 强度。
- `asr_start`：从哪个扩散步开始启用 ASR guidance。

直观上：

1. `w_video` 越大，生成越受视觉条件约束。
2. `w_asr` 越大，文本一致性越强，但也更可能牺牲自然度。
3. `asr_start` 越小，ASR guidance 介入越早。

## 11. 这个项目和常规 lip-to-speech 有什么不同

可以把 LipVoicer 与常见做法对比成下面这样：

1. 常规方法：视频直接回归声学特征。
2. LipVoicer：视频条件扩散生成声学特征。
3. 常规方法：最多只用视觉条件。
4. LipVoicer：再叠加一条由唇读文本驱动的 ASR guidance。

因此它的优势通常来自两个方面：

1. 扩散模型在声学细节建模上更强。
2. 文本 guidance 能提升语义正确率。

## 12. 读代码的推荐顺序

如果你准备系统看代码，建议按下面顺序：

1. 先看 [README.md](README.md) 了解任务和运行方式。
2. 再看 [configs/config.yaml](configs/config.yaml) 建立整体参数感知。
3. 接着看 [dataloaders/dataset_lipvoicer.py](dataloaders/dataset_lipvoicer.py#L38) 理解输入数据长什么样。
4. 再看 [models/model_builder.py](models/model_builder.py#L22) 和 [models/audiovisual_model.py](models/audiovisual_model.py#L13) 理解三分支怎么接起来。
5. 然后看 [models/lipreading_models/lipreading_model.py](models/lipreading_models/lipreading_model.py#L80) 和 [models/wavenet.py](models/wavenet.py#L171) 理解视觉编码器与扩散主干。
6. 再看 [train_melgen.py](train_melgen.py#L180) 理解训练目标。
7. 最后看 [inference_full_test_split.py](inference_full_test_split.py#L34) 和 [ASR/asr_models.py](ASR/asr_models.py#L5) 理解采样与文本引导。

## 13. 一个最简洁的心智模型

如果把整个系统压缩成一句工程上的理解，可以记成：

> LipVoicer = 嘴唇时序特征 + 人脸身份特征 作为条件，驱动一个 mel 频谱扩散模型；然后再用唇读文本通过 ASR 梯度对采样过程做语义纠偏；最后交给 HiFi-GAN 还原成语音。

也就是下面这条链：

```mermaid
graph LR
    A[Video] --> B[Lip Feature]
    A --> C[Face Identity]
    B --> D[Conditional Diffusion MelGen]
    C --> D
    E[Lipread Text] --> F[ASR Gradient Guidance]
    F --> D
    D --> G[Mel Spectrogram]
    G --> H[HiFi-GAN]
    H --> I[Speech]
```

## 14. 补充说明

仓库里已经有一个 [WORKFLOW.md](WORKFLOW.md)，但它更偏流程概览。这份文档的重点是把流程和实现细节对应起来，尤其是以下三点：

1. 三分支模型是怎么拼接的。
2. 扩散训练目标具体是什么。
3. ASR guidance 到底是怎样在采样时注入的。

如果你下一步准备继续深挖，我建议重点盯这几段代码：

- 视觉条件拼接：[models/audiovisual_model.py](models/audiovisual_model.py#L39)
- 扩散残差块：[models/wavenet.py](models/wavenet.py#L83)
- 训练损失：[train_melgen.py](train_melgen.py#L180)
- 采样循环：[inference_full_test_split.py](inference_full_test_split.py#L77)
- ASR 梯度注入：[inference_full_test_split.py](inference_full_test_split.py#L89)
