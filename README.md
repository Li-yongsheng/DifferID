# DifferID

**基于差分注意力与通道对齐的身份保持文本到视频生成**

DifferID 基于 ConsisID，使用参考图像和文本提示词生成保持主体身份的视频。差分注意力模块（Diff-3DAttn）与主干的三维全注意力并行，通过加权差分抑制身份无关的响应。跨帧通道对齐模块（CFCA）在 VAE 解码前分块对齐视频潜变量中的身份相关通道。训练时，Diff-3DAttn 使用人脸掩码加权的去噪损失，CFCA 使用按扩散时间步加权的去噪损失。

## 模型与实验设置

下表和 [论文实验配置](configs/paper_experiments.yaml) 对应论文第 2.5–2.6 节。实验使用单张 NVIDIA A100 GPU 和 bfloat16 混合精度。训练冻结 ConsisID 的全部预训练参数，先训练 Diff-3DAttn，再冻结该模块并训练 CFCA。两个阶段均使用 AdamW、批大小 1、梯度累积 4 步和余弦退火学习率调度。

| 阶段 | 模型与优化参数 |
| --- | --- |
| Diff-3DAttn | 差分系数初值 0.8，模块学习率 3 × 10⁻⁴，门控学习率 1 × 10⁻⁴，L2 正则化权重 1 × 10⁻⁴，训练 30 轮 |
| CFCA | 4 层、8 头的自回归 Transformer，每个潜变量块 4 帧，残差系数 0.1，学习率 5 × 10⁻⁴，L2 正则化权重 1 × 10⁻⁴，训练 50 轮 |
| 推理 | CogVideoX-DPM 调度器，50 个去噪步，CFG 为 6.0，分辨率 480 × 720（高 × 宽），49 帧，8 FPS |

### 数据与评估

论文从 ConsisID 数据中按视觉质量和身份清晰度筛选约 4,000 段训练视频，并采用 ConsisID 原测试集。测试集包含 30 个与训练集不重叠的身份，每个身份约 5 张参考图像，共 90 条评估提示词。FaceSim-Cur 和 FaceSim-Arc 分别采用 CurricularFace 和 ArcFace 特征，FID 在生成帧的人脸区域计算，CLIPScore 衡量文本与视频的语义对齐。

| 论文表 1 | FaceSim-Cur ↑ | FaceSim-Arc ↑ | FID ↓ | CLIPScore ↑ |
| --- | ---: | ---: | ---: | ---: |
| ConsisID | 0.451 | 0.434 | 186.322 | 27.586 |
| DifferID | 0.618 | 0.594 | 173.516 | 27.874 |

评估数据请从 [ConsisID 官方数据页](https://huggingface.co/datasets/BestWishYsh/ConsisID-preview-Data) 获取。评估脚本在 `--eval_data_path` 指定的路径下读取 `video_caption_eval_old.csv` 和 `face_images/`。ConsisID 基础权重的来源见 [官方模型页](https://huggingface.co/BestWishYsh/ConsisID-preview)。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| [`models/transformer_consisid.py`](models/transformer_consisid.py) | 主干、差分注意力和跨帧通道对齐 |
| [`tools/train_diff.py`](tools/train_diff.py) | Diff-3DAttn 训练 |
| [`tools/train_cfca.py`](tools/train_cfca.py) | CFCA 训练 |
| [`infer.py`](infer.py) | 视频生成，差分注意力和 CFCA 对应 `--enable_diffattention` 和 `--enable_tam` |
| [`eval/eval_all_in_once.py`](eval/eval_all_in_once.py) | 批量生成和评估 |

论文实验配置用于记录论文参数。训练脚本通过命令行和内部配置接收参数。设置论文中的 CFCA 学习率时，请使用 `--CFCA_lr 5e-4`。运行完整 DifferID 需要 ConsisID 基础权重及训练后的 Diff-3DAttn 和 CFCA 权重。

## 上游项目

实现基于 [ConsisID](https://github.com/PKU-YuanGroup/ConsisID)，并沿用 [Diffusers](https://github.com/huggingface/diffusers) 的 CogVideoX 组件。ConsisID 主干和推理代码包含 DifferID 的修改。第三方来源和许可见 [第三方声明](THIRD_PARTY_NOTICES.md)。
