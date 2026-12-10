import os
import logging
from typing import List, Optional, Tuple, Union

import cv2
import insightface
import numpy as np
import torch
from consisid_eva_clip import create_model_and_transforms
from consisid_eva_clip.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from facexlib.parsing import init_parsing_model
from facexlib.utils.face_restoration_helper import FaceRestoreHelper
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import normalize, resize
from transformers import T5EncoderModel, T5Tokenizer

from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid
from diffusers.utils import load_image

# 🔧 添加 logger 定义
logger = logging.getLogger(__name__)


###### pipeline ###
def resize_numpy_image_long(image, resize_long_edge=768):
    """
    Resize the input image to a specified long edge while maintaining aspect ratio.

    Args:
        image (numpy.ndarray): Input image (H x W x C or H x W).
        resize_long_edge (int): The target size for the long edge of the image. Default is 768.

    Returns:
        numpy.ndarray: Resized image with the long edge matching `resize_long_edge`, while maintaining the aspect
        ratio.
    """

    h, w = image.shape[:2]
    if max(h, w) <= resize_long_edge:
        return image
    k = resize_long_edge / max(h, w)
    h = int(h * k)
    w = int(w * k)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return image


def img2tensor(imgs, bgr2rgb=True, float32=True):
    """Numpy array to tensor.

    Args:
        imgs (list[ndarray] | ndarray): Input images.
        bgr2rgb (bool): Whether to change bgr to rgb.
        float32 (bool): Whether to change to float32.

    Returns:
        list[tensor] | tensor: Tensor images. If returned results only have
            one element, just return tensor.
    """

    def _totensor(img, bgr2rgb, float32):
        if img.shape[2] == 3 and bgr2rgb:
            if img.dtype == "float64":
                img = img.astype("float32")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img.transpose(2, 0, 1))
        if float32:
            img = img.float()
        return img

    if isinstance(imgs, list):
        return [_totensor(img, bgr2rgb, float32) for img in imgs]
    return _totensor(imgs, bgr2rgb, float32)


def to_gray(img):
    """
    Converts an RGB image to grayscale by applying the standard luminosity formula.

    Args:
        img (torch.Tensor): The input image tensor with shape (batch_size, channels, height, width).
                             The image is expected to be in RGB format (3 channels).

    Returns:
        torch.Tensor: The grayscale image tensor with shape (batch_size, 3, height, width).
                      The grayscale values are replicated across all three channels.
    """
    x = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    x = x.repeat(1, 3, 1, 1)
    return x


def process_face_embeddings(
    face_helper_1,
    clip_vision_model,
    face_helper_2,
    eva_transform_mean,
    eva_transform_std,
    app,
    device,
    weight_dtype,
    image,
    original_id_image=None,
    is_align_face=True,
):
    """
    核心的人脸特征提取函数。
    
    这个函数执行完整的人脸处理流程，包括：
    1. 使用 InsightFace (antelopev2) 检测人脸并提取身份向量
    2. 使用 FaceRestoreHelper 进行人脸对齐
    3. 使用 BiSeNet 进行人脸解析（分割五官区域）
    4. 使用 EVA-CLIP 提取语义特征
    5. 融合所有特征生成最终的身份条件向量

    Args:
        face_helper_1: FaceRestoreHelper 对象，用于人脸检测、对齐和解析
        clip_vision_model: EVA-CLIP 视觉编码器，用于提取语义特征
        face_helper_2: InsightFace 辅助模型，用于提取身份向量（备用）
        eva_transform_mean: EVA 模型的图像标准化均值
        eva_transform_std: EVA 模型的图像标准化标准差
        app: InsightFace 的 FaceAnalysis 应用实例（antelopev2），核心身份识别模型
        device: 计算设备（'cuda' 或 'cpu'）
        weight_dtype: 权重数据类型（如 torch.bfloat16）
        image: 输入图像（RGB 格式，numpy 数组，像素值范围 [0, 255]）
        original_id_image: 原始图像（可选，当 is_align_face=False 时使用）
        is_align_face: 是否进行人脸对齐（默认 True）

    Returns:
        Tuple:
            - id_cond: 融合后的身份条件向量 [batch, 1280] = InsightFace [512] + EVA-CLIP [768]
            - id_vit_hidden: EVA-CLIP 的多层隐藏状态（列表，共5层），每层 [batch, 577, 1024]
            - return_face_features_image_2: 处理后的面部特征图像 [batch, 3, 512, 512]
            - face_kps: 人脸关键点坐标（5个点：双眼、鼻尖、嘴角）
    """

    # ==================== 第1步：初始化并转换图像格式 ====================
    face_helper_1.clean_all()  # 清空 face_helper_1 的缓存，准备处理新图像
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # 转换为 BGR 格式（OpenCV 标准格式）

    # ==================== 第2步：使用 InsightFace (antelopev2) 检测人脸并提取身份向量 ====================
    # app 是 antelopev2 模型，这是最核心的身份识别模型
    face_info = app.get(image_bgr)  # 检测图像中的所有 faces，返回人脸信息列表
    
    if len(face_info) > 0:
        # 如果检测到多张人脸，选择面积最大的那一张（通常是最清晰、最完整的人脸）
        face_info = sorted(face_info, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))[
            -1
        ]
        id_ante_embedding = face_info["embedding"]  # 提取身份向量 (512,)
        face_kps = face_info["kps"]  # 提取关键点坐标（5个点）
    else:
        # 如果 InsightFace 没有检测到人脸，先设为 None，后续会用其他方法尝试
        id_ante_embedding = None
        face_kps = None

    # ==================== 第3步：使用 FaceRestoreHelper 进行人脸对齐 ====================
    # 这一步会生成一个标准化的、姿态端正的 512x512 人脸图像
    face_helper_1.read_image(image_bgr)  # 读取图像到 face_helper_1
    face_helper_1.get_face_landmarks_5(only_center_face=True)  # 检测5个关键点（双眼、鼻尖、嘴角）
    
    # 如果 InsightFace 没有提供关键点，使用 face_helper_1 检测到的关键点
    if face_kps is None:
        face_kps = face_helper_1.all_landmarks_5[0]
    
    # 根据关键点进行人脸对齐（旋转、缩放、裁剪）
    face_helper_1.align_warp_face()
    
    # 检查对齐是否成功
    if len(face_helper_1.cropped_faces) == 0:
        raise RuntimeError("facexlib align face fail")
    
    # 获取对齐后的标准人脸图像 (512, 512, 3)，RGB 格式
    align_face = face_helper_1.cropped_faces[0]

    # ==================== 第4步：备用身份向量提取 ====================
    # 如果 InsightFace (antelopev2) 没有成功提取身份向量，使用 face_helper_2 (glintr100) 从对齐后的人脸提取
    # 
    # 【antelopev2 和 glintr100 的区别】：
    # 
    # 1. antelopev2 (app/face_main_model):
    #    - 类型：完整的模型包（FaceAnalysis），包含多个组件
    #    - 功能：集成了人脸检测 + 关键点定位 + 身份向量提取
    #    - 输入：原始图像（任意尺寸）
    #    - 输出：人脸边界框、关键点、身份向量 [512]
    #    - 优势：功能全面，可以处理原始图像，自动完成检测和提取
    #    - 劣势：如果原始图像中的人脸检测失败，就无法提取特征
    #
    # 2. glintr100 (face_helper_2):
    #    - 类型：单独的 ONNX 模型（只包含特征提取部分）
    #    - 功能：仅进行身份向量提取（需要输入已经对齐好的人脸图像）
    #    - 输入：对齐后的标准人脸图像（通常是 112x112 或 512x512）
    #    - 输出：身份向量 [512]
    #    - 优势：专门针对对齐后的人脸优化，即使原始检测失败，也能从对齐后的人脸提取特征
    #    - 劣势：不能独立工作，需要先有人脸对齐的结果
    #
    # 在这个代码中，glintr100 作为"备用方案"：
    # - 如果 antelopev2 在原始图像上成功检测到人脸 → 使用 antelopev2 的结果
    # - 如果 antelopev2 检测失败 → 使用 face_helper_1 对齐人脸，然后用 glintr100 提取特征
    if id_ante_embedding is None:
        # 🔧 降低日志级别: 这是正常的备用机制,不需要每次都打印警告
        # print("fail to detect face using insightface, extract embedding on align face")
        logger.debug("InsightFace 主检测器未检测到人脸,使用备用提取器从对齐人脸提取特征")
        id_ante_embedding = face_helper_2.get_feat(align_face)  # 从对齐后的人脸提取特征

    # ==================== 第5步：转换身份向量为 PyTorch 张量 ====================
    id_ante_embedding = torch.from_numpy(id_ante_embedding).to(device, weight_dtype)  # 转换为 tensor [512]
    if id_ante_embedding.ndim == 1:
        id_ante_embedding = id_ante_embedding.unsqueeze(0)  # 添加 batch 维度 [1, 512]

    # ==================== 第6步：人脸解析（Face Parsing） ====================
    # 使用 BiSeNet 模型将人脸分割成不同的区域（头发、眼睛、鼻子、嘴巴、皮肤等）
    if is_align_face:
        # 将对齐后的人脸转换为 tensor 格式
        input = img2tensor(align_face, bgr2rgb=True).unsqueeze(0) / 255.0  # [1, 3, 512, 512]，归一化到 [0,1]
        input = input.to(device, dtype=weight_dtype)

        # 使用 BiSeNet 进行人脸解析
        # 输入需要先进行标准化（使用 ImageNet 的均值和标准差）
        parsing_out = face_helper_1.face_parse(normalize(input, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))[0]
        parsing_out = parsing_out.argmax(dim=1, keepdim=True)  # 获取每个像素的类别 [1, 1, 512, 512]
        
        # 定义背景标签（这些区域会被替换为白色）
        bg_label = [0, 16, 18, 7, 8, 9, 14, 15]  # 包括背景、头发、脖子等非面部区域
        bg = sum(parsing_out == i for i in bg_label).bool()  # 生成背景 mask
        
        white_image = torch.ones_like(input)  # 创建白色图像 [1, 3, 512, 512]
        
        # 生成两种版本的面部特征图像：
        # 1. return_face_features_image: 背景为白色，面部区域为灰度图（用于 EVA-CLIP）
        # 2. return_face_features_image_2: 背景为白色，面部区域为彩色图（用于返回）
        return_face_features_image = torch.where(bg, white_image, to_gray(input))  # 背景白色，面部灰度
        return_face_features_image_2 = torch.where(bg, white_image, input)  # 背景白色，面部彩色
    else:
        # 如果不进行对齐，直接使用原始图像
        original_image_bgr = cv2.cvtColor(original_id_image, cv2.COLOR_RGB2BGR)
        input = img2tensor(original_image_bgr, bgr2rgb=True).unsqueeze(0) / 255.0
        input = input.to(device, dtype=weight_dtype)
        return_face_features_image = return_face_features_image_2 = input

    # ==================== 第7步：使用 EVA-CLIP 提取语义特征 ====================
    # 将面部特征图像调整到 EVA-CLIP 的输入尺寸（336x336）
    face_features_image = resize(
        return_face_features_image, clip_vision_model.image_size, InterpolationMode.BICUBIC
    )  # [1, 3, 336, 336]
    
    # 使用 EVA 模型的标准化参数进行归一化
    face_features_image = normalize(face_features_image, eva_transform_mean, eva_transform_std)
    
    # 通过 EVA-CLIP 模型提取特征
    # return_all_features=False: 不返回所有层的特征
    # return_hidden=True: 返回隐藏状态（多层特征）
    # shuffle=False: 不随机打乱
    id_cond_vit, id_vit_hidden = clip_vision_model(
        face_features_image.to(weight_dtype), return_all_features=False, return_hidden=True, shuffle=False
    )
    # id_cond_vit: [1, 768] - EVA-CLIP 的最终输出特征
    # id_vit_hidden: 列表，包含5层隐藏状态，每层 [1, 577, 1024]
    
    # ==================== 第8步：归一化 EVA-CLIP 特征 ====================
    # 对特征向量进行 L2 归一化，使其成为单位向量
    # 这有助于特征融合和后续的相似度计算
    id_cond_vit_norm = torch.norm(id_cond_vit, 2, 1, True)  # 计算 L2 范数
    id_cond_vit = torch.div(id_cond_vit, id_cond_vit_norm)  # 归一化

    # ==================== 第9步：融合身份向量和语义特征 ====================
    # 将 InsightFace 的身份向量 [1, 512] 和 EVA-CLIP 的语义特征 [1, 768] 拼接
    # 生成最终的身份条件向量 [1, 1280]
    # 这个向量包含了这个人的"数字身份证"（身份信息）和"语义描述"（表情、神态等）
    id_cond = torch.cat(
        [id_ante_embedding, id_cond_vit], dim=-1
    )  # [1, 512] + [1, 768] -> [1, 1280]，
    #id_ante_embedding前 512 维: 来自 InsightFace (antelopev2) 的身份向量，id_cond_vit后 768 维: 来自 EVA-CLIP 的最终输出特征

    # ==================== 返回结果 ====================
    return (
        id_cond,                      # [1, 1280] - 融合后的身份条件向量，前 512 维: 来自 InsightFace (antelopev2) 的身份向量，后 768 维: 来自 EVA-CLIP 的最终输出特征
        id_vit_hidden,                # 列表，5层 EVA-CLIP 隐藏状态，每层 [1, 577, 1024]
        return_face_features_image_2,  # [1, 3, 512, 512] - 处理后的面部特征图像
        face_kps,                     # 5个关键点坐标
    )


def process_face_embeddings_infer(
    face_helper_1,
    clip_vision_model,
    face_helper_2,
    eva_transform_mean,
    eva_transform_std,
    app,
    device,
    weight_dtype,
    img_file_path,
    is_align_face=True,
):
    """
    推理时处理人脸嵌入的主函数。
    
    这个函数是 ConsisID 推理流程的入口点，负责从用户输入的图像中提取所有用于身份保持的特征。
    它会调用底层的 process_face_embeddings 函数执行实际的特征提取，然后对结果进行格式转换。

    Args:
        face_helper_1: 第一个面部辅助工具（FaceRestoreHelper），用于人脸检测、对齐和解析
        clip_vision_model: EVA-CLIP 视觉编码器，用于提取语义特征
        face_helper_2: 第二个面部辅助工具（InsightFace），用于提取身份向量
        eva_transform_mean: EVA 模型的图像标准化均值
        eva_transform_std: EVA 模型的图像标准化标准差
        app: InsightFace 的 FaceAnalysis 应用实例（antelopev2），用于人脸检测和身份识别
        device: 计算设备（'cuda' 或 'cpu'）
        weight_dtype: 权重数据类型（如 torch.bfloat16）
        img_file_path: 输入图像路径（字符串）或 numpy 数组
        is_align_face: 是否进行人脸对齐（默认 True，确保人脸姿态标准）

    Returns:
        Tuple:
            - id_cond: 融合后的身份条件向量 [batch, 1280]
                      = InsightFace 身份向量 [512] + EVA-CLIP 特征 [768]
            - id_vit_hidden: EVA-CLIP 的多层隐藏状态（列表，共5层）
                           每层 [batch, 577, 1024]
            - image: 处理后的对齐人脸图像（PIL Image 格式）
            - face_kps: 人脸关键点坐标（5个点：双眼、鼻尖、嘴角）
    """

    # ==================== 第1步：加载和预处理输入图像 ====================
    # 根据输入类型（文件路径或 numpy 数组）加载图像
    if isinstance(img_file_path, str):
        # 如果是文件路径，使用 load_image 加载并转换为 RGB 格式
        image = np.array(load_image(image=img_file_path).convert("RGB"))
    else:
        # 如果已经是 numpy 数组，直接使用
        # ImageOps.exif_transpose 用于处理图像的 EXIF 方向信息（自动旋转）
        image = np.array(ImageOps.exif_transpose(Image.fromarray(img_file_path)).convert("RGB"))

    # ==================== 第2步：调整图像大小 ====================
    # 将图像的长边缩放到 1024 像素，保持宽高比
    # 这样可以确保图像不会太大（节省计算资源），也不会太小（保证人脸检测精度）
    image = resize_numpy_image_long(image, 1024)
    original_id_image = image  # 保存原始图像，用于后续处理

    # ==================== 第3步：提取人脸特征 ====================
    # 调用核心的特征提取函数，执行以下操作：
    # 1. 使用 face_helper_1 和 app 检测人脸
    # 2. 使用 app (antelopev2) 提取 InsightFace 身份向量 [512]
    # 3. 使用 face_helper_1 进行人脸对齐（生成 512x512 的标准人脸）
    # 4. 使用 face_clip_model (EVA-CLIP) 提取语义特征 [768] 和多层隐藏状态
    # 5. 使用 face_helper_1 进行人脸解析（分割五官区域）
    # 6. 融合所有特征，生成 id_cond [1280]
    id_cond, id_vit_hidden, align_crop_face_image, face_kps = process_face_embeddings(
        face_helper_1,
        clip_vision_model,
        face_helper_2,
        eva_transform_mean,
        eva_transform_std,
        app,
        device,
        weight_dtype,
        image,
        original_id_image,
        is_align_face,
    )

    # ==================== 第4步：格式转换 ====================
    # 将处理后的对齐人脸图像（torch tensor）转换回 PIL Image 格式
    # 这样便于后续的可视化或保存
    tensor = align_crop_face_image.cpu().detach()  # 从 GPU 移到 CPU，并断开梯度追踪
    tensor = tensor.squeeze()  # 移除 batch 维度 [1, 3, 512, 512] -> [3, 512, 512]
    tensor = tensor.permute(1, 2, 0)  # 从 [C, H, W] 转换为 [H, W, C] 格式
    tensor = tensor.numpy() * 255  # 转换为 numpy 数组，并将 [0,1] 范围转换为 [0,255]
    tensor = tensor.astype(np.uint8)  # 转换为 uint8 类型（图像的标准格式）
    image = ImageOps.exif_transpose(Image.fromarray(tensor))  # 转换为 PIL Image，并处理 EXIF 方向

    # ==================== 返回结果 ====================
    return id_cond, id_vit_hidden, image, face_kps


def prepare_face_models(model_path, device, dtype):
    """
    准备所有用于面部识别任务的模型。

    Parameters:
    - model_path: 包含模型文件的目录路径。
    - device: 模型将加载到的设备（例如 'cuda' 或 'cpu'）。
    - dtype: 模型推理时使用的数据类型（例如 torch.float32）。

    Returns:
    - face_helper_1: 第一个面部辅助工具（用于检测和解析）。
    - face_helper_2: 第二个面部辅助工具（InsightFace模型）。
    - face_clip_model: 用于提取面部特征的CLIP模型。
    - face_main_model: 主要的面部身份分析模型。
    - eva_transform_mean: 图像标准化的均值。
    - eva_transform_std: 图像标准化的标准差。
    """
    # --- 步骤 1: 初始化面部预处理工具 ---
    
    # 加载模型 1: RetinaFace-ResNet50 (作为 FaceRestoreHelper 的一部分)
    # 作用: 这是一个高效的人脸检测模型，负责在输入的任意图像中快速、准确地定位出人脸的位置和边界框。
    #      它是所有后续人脸处理步骤的基础。
    face_helper_1 = FaceRestoreHelper(#FaceRestoreHelper类的实例化，内部封装了人脸处理所需的模型和逻辑。
        upscale_factor=1,#设置放大倍数。这里设置为 1，意味着在这一步不进行任何图像放大操作，保持原始尺寸。
        face_size=512,#它规定了经过处理后，最终输出的人脸图像必须是 512x512 像素。无论输入的原始人脸多大或多小，都会被统一调整到这个标准尺寸。这是为了满足后续神经网络模型对输入尺寸的固定要求。
        crop_ratio=(1, 1),#设置裁剪框的长宽比。(1, 1) 表示裁剪一个正方形区域。这确保了裁剪出的人脸不会因为比例问题而变形。
        det_model="retinaface_resnet50", # 使用 RetinaFace ResNet50 模型进行人脸检测
        save_ext="png",#设置保存的图像格式是png
        device=device,#设置运行设备GPU
        model_rootpath=os.path.join(model_path, "face_encoder"),#去哪里寻找它需要的模型权重文件
    )#FaceRestoreHelper类的实例功能：
    #1.人脸检测 (Face Detection)，它能在一张任意的输入图像中，自动检测并定位出所有的人脸。内部通常会调用一个强大的人脸检测模型，比如您代码中配置的 RetinaFace-ResNet50。
    #2.人脸对齐 (Face Alignment)，定位出面部的关键点（如眼睛中心、鼻尖、嘴角）。然后，利用这些关键点信息，对人脸图像进行旋转、缩放等几何变换，将人脸“摆正”，使其处于一个标准的、居中的姿态。这需要一个关键点定位模型
    #3.人脸裁剪与尺寸标准化 (Face Cropping & Resizing)，输出: 一张 512x512 像素的正方形人脸图像。在人脸对齐之后，它会根据设定的参数（如 crop_ratio）裁剪出一个干净的人脸区域，并将其统一缩放到一个固定的尺寸（如您代码中配置的 face_size=512）。
    #4.人脸解析 (Face Parsing)，对标准化的脸部图像进行像素级的语义分割，区分出皮肤、头发、眼睛、鼻子、嘴巴等不同区域。调用一个专门的人脸解析模型，比如您代码中加载的 BiSeNet。输出: 一张分割图（mask），每个区域用不同的颜色或值表示。


    # 加载模型 2: BiSeNet (Bilateral Segmentation Network)
    # 作用: 这是一个轻量级的人脸解析(Parsing)模型。它能将人脸分割成不同的区域，
    #      例如头发、眼睛、鼻子、嘴巴、皮肤等。这对于后续更精细的面部处理和对齐非常重要。
    face_helper_1.face_parse = None
    face_helper_1.face_parse = init_parsing_model(#init_parsing_model方法的返回结果给了face_helper_1.face_parse，以后直接用face_helper_1.face_parse就能实现人脸解析，得到人脸各个区域的分割图了
        model_name="bisenet", device=device, model_rootpath=os.path.join(model_path, "face_encoder")
    )#最后这个face_helper_1是一个有多个功能的工具箱，他里面有很多方法能实现不同的功能，因为内置了很多不同模型。
    
    # 加载模型 3: glintr100.onnx (来自 InsightFace)
    # 作用: 这是 InsightFace 模型库中的一个人脸识别模型。在这里它作为辅助工具，
    #      可能用于提供高质量的人脸关键点信息或初步的特征向量，帮助进行精确的人脸对齐。
    face_helper_2 = insightface.model_zoo.get_model(
        f"{model_path}/face_encoder/models/antelopev2/glintr100.onnx", providers=["CUDAExecutionProvider"]
    )#从 insightface 库的模型仓库 (model_zoo) 中加载一个预训练好的模型。给face_helper_2
    face_helper_2.prepare(ctx_id=0)
    #insightface能实现的功能
    #1.高精度人脸特征提取：输入一张对齐好的人脸图像，输出一个高维度的数学向量
    #2.高精度人脸对齐，insightface 模型通常也内置了非常精确的5点关键点检测功能（双眼中心、鼻尖、嘴角两端）。

    # --- 步骤 2: 加载面部特征提取器 ---

    # 加载模型 4: EVA02-CLIP (视觉部分)
    # 作用: 这是一个强大的视觉-语言大模型。我们只使用其视觉编码器部分。
    #      它擅长提取人脸的高层次、带有丰富语义的特征，捕捉的是人脸的“感觉”和“神态”，
    #      而不仅仅是几何结构。这些特征对于生成富有表现力的视频至关重要。
    model, _, _ = create_model_and_transforms(
        "EVA02-CLIP-L-14-336",
        os.path.join(model_path, "face_encoder", "EVA02_CLIP_L_336_psz14_s6B.pt"),
        force_custom_clip=True,#这可能是一个自定义参数，强制函数使用项目内提供的特定 CLIP 实现，而不是某个标准库里的默认实现。
    )#加载CLIP模型
    face_clip_model = model.visual#从完整的 CLIP 模型中，只把处理图像的那一部分（即视觉编码器）提取出来。交给face_clip_model
    
    # 从加载的CLIP模型中获取其训练时使用的图像标准化参数。在它“学习”的整个过程中，所有喂给它的图片，都预先使用了一组固定的 mean 和 std 进行了标准化处理。
    #这个模型已经完全适应了这种经过特定 mean 和 std “调味”过的数据。它的内部权重、神经元的激活方式，都是为处理这种特定分布的数据而优化的。
    #现在，我们要用这个训练好的模型来处理我们自己的新图片。如果我们不使用完全相同的 mean 和 std 对新图片进行标准化，那么我们喂给模型的数据，就相当于一种它从未见过的、“味道”完全不对的“怪异食材”。
    #模型面对这种“怪异食材”，会感到“困惑”，无法正确理解其内容，最终输出的特征向量也将是错误和无意义的。
    eva_transform_mean = getattr(face_clip_model, "image_mean", OPENAI_DATASET_MEAN)
    eva_transform_std = getattr(face_clip_model, "image_std", OPENAI_DATASET_STD)#获取CLIP训练时的均值和方差，没有的话，就用流传最广的、大家都知道的“标准秘方”。OPENAI_DATASET_STD
    if not isinstance(eva_transform_mean, (list, tuple)):#检查 eva_transform_mean 是不是一个列表或元组。为什么检查: 彩色图像有 R, G, B 三个通道，通常每个通道都需要一个独立的均值。所以，正确的格式应该是 [mean_R, mean_G, mean_B] 这样的列表或元组。
        eva_transform_mean = (eva_transform_mean,) * 3#如果 eva_transform_mean 只是一个单一的数值（比如 0.5），这行代码会把它转换成一个包含三个相同数值的元组（比如 (0.5, 0.5, 0.5)）。这是一种简化的处理方式，假设三个通道的均值相同。
    if not isinstance(eva_transform_std, (list, tuple)):
        eva_transform_std = (eva_transform_std,) * 3#逻辑与上面的均值格式化完全一样，确保标准差也是一个包含三个数值的元组。

    # 加载模型 5: antelopev2 (来自 InsightFace 的 FaceAnalysis)
    # 作用: 这是整个系统的核心身份识别模型。它负责生成最终的、最关键的 "Face ID" 嵌入向量。
    #      这个向量高度浓缩了一个人的身份信息，具有极强的区分度。视频生成模型将强力依赖
    #      这个向量来确保生成的人脸在不同帧、不同姿态和表情下都保持身份一致性。
    face_main_model = FaceAnalysis(#
        name="antelopev2", root=os.path.join(model_path, "face_encoder"), providers=["CUDAExecutionProvider"]
    )#启动并配置 insightface 库的王牌模型 antelopev2，并将其命名为 face_main_model。能够输出人脸的边界框坐标。人脸的关键点坐标。最重要的：一个 512 维的浮点数数组，也就是这个人的 Face ID。
    face_main_model.prepare(ctx_id=0, det_size=(640, 640))#在处理输入图像之前，先把图像缩放到 640x640 的尺寸

    # --- 步骤 3: 将所有模型迁移到指定设备并设置为战备状态 ---
    face_helper_1.face_det.eval()
    face_helper_1.face_parse.eval()
    face_clip_model.eval()#.eval()关闭两个只在训练时才需要的功能

    # 🔧 重要修复: 所有模型都需要转换到相同的 dtype，避免类型不匹配
    # 确保 RetinaFace、BiSeNet、EVA-CLIP 使用统一的数据类型
    face_helper_1.face_det.to(device, dtype=dtype)
    face_helper_1.face_parse.to(device, dtype=dtype)
    face_clip_model.to(device, dtype=dtype)

    # --- 步骤 4: 返回所有准备好的模型和工具 ---
    return face_helper_1, face_helper_2, face_clip_model, face_main_model, eva_transform_mean, eva_transform_std


###### train ###
def _get_t5_prompt_embeds(
    tokenizer: T5Tokenizer,
    text_encoder: T5EncoderModel,
    prompt: Union[str, List[str]],
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = 226,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    text_input_ids=None,
):
    """
    Generate prompt embeddings using the T5 model for a given prompt or list of prompts.

    Args:
        tokenizer (T5Tokenizer): Tokenizer used to encode the text prompt(s).
        text_encoder (T5EncoderModel): Pretrained T5 encoder model to generate embeddings.
        prompt (Union[str, List[str]]): Single prompt or list of prompts to encode.
        num_videos_per_prompt (int, optional): Number of video embeddings to generate per prompt. Defaults to 1.
        max_sequence_length (int, optional): Maximum length for the tokenized prompt. Defaults to 226.
        device (Optional[torch.device], optional): The device on which to run the model (e.g., "cuda", "cpu").
        dtype (Optional[torch.dtype], optional): The data type for the embeddings (e.g., torch.float32).
        text_input_ids (optional): Pre-tokenized input IDs. If not provided, tokenizer is used to encode the prompt.

    Returns:
        torch.Tensor: The generated prompt embeddings reshaped for the specified number of video generations per prompt.
    """

    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    else:
        if text_input_ids is None:
            raise ValueError("`text_input_ids` must be provided when the tokenizer is not specified.")

    prompt_embeds = text_encoder(text_input_ids.to(device))[0]
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

    # duplicate text embeddings for each generation per prompt, using mps friendly method
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

    return prompt_embeds


def encode_prompt(
    tokenizer: T5Tokenizer,
    text_encoder: T5EncoderModel,
    prompt: Union[str, List[str]],
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = 226,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    text_input_ids=None,
):
    """
    Encode the given prompt(s) into embeddings using the T5 model.

    This function wraps the _get_t5_prompt_embeds function to generate prompt embeddings
    for a given prompt or list of prompts. It allows for generating multiple embeddings
    per prompt, useful for tasks like video generation.

    Args:
        tokenizer (T5Tokenizer): Tokenizer used to encode the text prompt(s).
        text_encoder (T5EncoderModel): Pretrained T5 encoder model to generate embeddings.
        prompt (Union[str, List[str]]): Single prompt or list of prompts to encode.
        num_videos_per_prompt (int, optional): Number of video embeddings to generate per prompt. Defaults to 1.
        max_sequence_length (int, optional): Maximum length for the tokenized prompt. Defaults to 226.
        device (Optional[torch.device], optional): The device on which to run the model (e.g., "cuda", "cpu").
        dtype (Optional[torch.dtype], optional): The data type for the embeddings (e.g., torch.float32).
        text_input_ids (optional): Pre-tokenized input IDs. If not provided, tokenizer is used to encode the prompt.

    Returns:
        torch.Tensor: The generated prompt embeddings reshaped for the specified number of video generations per prompt.
    """

    prompt = [prompt] if isinstance(prompt, str) else prompt
    prompt_embeds = _get_t5_prompt_embeds(
        tokenizer,
        text_encoder,
        prompt=prompt,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length,
        device=device,
        dtype=dtype,
        text_input_ids=text_input_ids,
    )
    return prompt_embeds


def compute_prompt_embeddings(
    tokenizer, text_encoder, prompt, max_sequence_length, device, dtype, requires_grad: bool = False
):
    """
    Compute the prompt embeddings based on whether gradient computation is required.

    This function generates embeddings for a given prompt or list of prompts, either
    with or without gradient tracking, depending on the `requires_grad` argument. It
    uses the `encode_prompt` function to generate embeddings for the provided prompt(s).

    Args:
        tokenizer (T5Tokenizer): Tokenizer used to encode the text prompt(s).
        text_encoder (T5EncoderModel): Pretrained T5 encoder model to generate embeddings.
        prompt (Union[str, List[str]]): Single prompt or list of prompts to encode.
        max_sequence_length (int): Maximum length for the tokenized prompt.
        device (torch.device): The device on which to run the model (e.g., "cuda", "cpu").
        dtype (torch.dtype): The data type for the embeddings (e.g., torch.float32).
        requires_grad (bool, optional): Whether the embeddings should require gradient computation. Defaults to False.

    Returns:
        torch.Tensor: The generated prompt embeddings.
    """

    if requires_grad:
        prompt_embeds = encode_prompt(
            tokenizer,
            text_encoder,
            prompt,
            num_videos_per_prompt=1,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )
    else:
        with torch.no_grad():
            prompt_embeds = encode_prompt(
                tokenizer,
                text_encoder,
                prompt,
                num_videos_per_prompt=1,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )
    return prompt_embeds


def prepare_rotary_positional_embeddings(
    height: int,
    width: int,
    num_frames: int,
    vae_scale_factor_spatial: int = 8,
    patch_size: int = 2,
    patch_size_t: int = None,
    attention_head_dim: int = 64,
    device: Optional[torch.device] = None,
    base_height: int = 480,
    base_width: int = 720,
) -> Tuple[torch.Tensor, torch.Tensor]:
    grid_height = height // (vae_scale_factor_spatial * patch_size)
    grid_width = width // (vae_scale_factor_spatial * patch_size)
    base_size_width = base_width // (vae_scale_factor_spatial * patch_size)
    base_size_height = base_height // (vae_scale_factor_spatial * patch_size)

    if patch_size_t is None:
        # Version 1.0
        grid_crops_coords = get_resize_crop_region_for_grid(
            (grid_height, grid_width), base_size_width, base_size_height
        )
        freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
            embed_dim=attention_head_dim,
            crops_coords=grid_crops_coords,
            grid_size=(grid_height, grid_width),
            temporal_size=num_frames,
        )
    else:
        # Version 1.5
        base_num_frames = (num_frames + patch_size_t - 1) // patch_size_t

        freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
            embed_dim=attention_head_dim,
            crops_coords=None,
            grid_size=(grid_height, grid_width),
            temporal_size=base_num_frames,
            grid_type="slice",
            max_size=(base_size_height, base_size_width),
        )

    freqs_cos = freqs_cos.to(device=device)
    freqs_sin = freqs_sin.to(device=device)
    return freqs_cos, freqs_sin


def tensor_to_pil(src_img_tensor):
    """
    Converts a tensor image to a PIL image.

    This function takes an input tensor with the shape (C, H, W) and converts it
    into a PIL Image format. It ensures that the tensor is in the correct data
    type and moves it to CPU if necessary.

    Parameters:
        src_img_tensor (torch.Tensor): Input image tensor with shape (C, H, W),
            where C is the number of channels, H is the height, and W is the width.

    Returns:
        PIL.Image: The converted image in PIL format.
    """

    img = src_img_tensor.clone().detach()
    if img.dtype == torch.bfloat16:
        img = img.to(torch.float32)
    img = img.cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    img = img.astype(np.uint8)
    pil_image = Image.fromarray(img)
    return pil_image
