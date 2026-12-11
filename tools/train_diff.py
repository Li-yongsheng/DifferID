#!/usr/bin/env python3

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
import argparse
from typing import Dict, Any
from tqdm import tqdm

# 🔧 扩散训练必需组件
from diffusers import AutoencoderKLCogVideoX
from transformers import T5EncoderModel, T5Tokenizer

from models.transformer_consisid import ConsisIDTransformer3DModel
from models.consisid_utils import prepare_face_models, encode_prompt, prepare_rotary_positional_embeddings
from video_data_loader import create_video_dataloader

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DifferTrainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16  # 与 face_enhancer 一致，使用 bfloat16
        self.setup_model()
        self.setup_optimizer()
        
    def setup_model(self):
        """设置模型，只训练 Differ 模块"""
        logger.info("🚀 加载 ConsisID 模型并启用 Differ...")
        
        # 加载预训练模型
        model_path = self.config.get('model_path', 'ckpts')
        
        # 🔧 加载 Scheduler（扩散调度器，.）
        from diffusers import CogVideoXDPMScheduler
        self.scheduler = CogVideoXDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
        logger.info("✅ Scheduler (扩散调度器) 加载成功")
        
        # 创建 Transformer，启用 Differ
        transformer_kwargs = {
            'torch_dtype': torch.bfloat16,  # 与 face_enhancer 一致
            'is_train_face': True,          # ✅ 启用 LFE
            'enable_Differ': self.config.get('enable_Differ', False),  # 🔧 从配置读取，默认False
            'diffattn_interval': self.config.get('diffattn_interval', 20),  # 🔧 从配置读取，默认20
            'is_kps': False,
            'LFE_num_querie': 32,
            'LFE_output_dim': 2048,
            'cross_attn_interval': 2,
        }
        
        self.transformer = ConsisIDTransformer3DModel.from_pretrained_cus(
            model_path,
            subfolder="transformer",
            transformer_additional_kwargs=transformer_kwargs,
        ).to(self.device, dtype=self.dtype)  # 🔧 关键修复：同时指定 device 和 dtype（.）

        # 🔧 输出 Differ 状态
        if self.config.get('enable_Differ', False):
            logger.info("✅ Differ 已启用")
        else:
            logger.warning("⚠️ Differ 未启用（如需启用，请添加 --enable_Differ 参数）")
        
        # 🔧 启用梯度检查点以节省显存（与 face_enhancer 一致）
        self.transformer.enable_gradient_checkpointing()
        logger.info("✅ 已启用梯度检查点 (Gradient Checkpointing)")
        
        # 🔧 存储模型配置常量（用于 RoPE 等）
        self.model_config = self.transformer.config

        # ==================== 模型结构验证 ====================
        has_lfe = hasattr(self.transformer, 'local_facial_extractor')
        has_pca = hasattr(self.transformer, 'perceiver_cross_attention')
        
        # 🔧 验证：Differ 模块
        has_diffattn = False
        diffattn_count = 0
        diffattn_blocks = []
        
        for i, block in enumerate(self.transformer.transformer_blocks):
            if hasattr(block, 'enable_Differ') and block.enable_Differ:
                has_diffattn = True
                diffattn_blocks.append(i)
        
        # 统计 Differ 相关的参数数量
        for name, module in self.transformer.named_modules():
            if 'diff_attn' in name:
                diffattn_count += 1
        
        if has_diffattn:
            logger.info(f"✅ [结构验证] Differ 模块初始化成功")
            logger.info(f"   - 启用 Differ 的 Block: {diffattn_blocks}")
            logger.info(f"   - 总计: {len(diffattn_blocks)}/42 个 Block 启用")
            logger.info(f"   - 检测到的 Differ 相关组件数: {diffattn_count}")
        else:
            logger.warning(f"⚠️ [结构验证] Differ 模块未启用")
        
        if has_lfe and has_pca:
            logger.info(f"✅ [结构验证] 身份保持模块初始化成功 (LFE + PCA)")
        else:
            logger.warning(f"⚠️ [结构验证] 身份保持模块状态异常")
        
        # 🔧 加载 VAE 模型（使用 CPU Offload 节省显存）
        logger.info("🔧 加载 VAE 模型...")
        try:
            self.vae = AutoencoderKLCogVideoX.from_pretrained(
                model_path,
                subfolder="vae",
                torch_dtype=torch.bfloat16
            ).to('cpu')  # ✅ 先放在 CPU 上
            self.vae.requires_grad_(False)
            self.vae.enable_slicing()
            self.vae.enable_tiling()
            self.vae_scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.476986)
            self.vae_scale_factor_spatial = 2 ** (len(self.vae.config.block_out_channels) - 1)
            logger.info(f"✅ VAE 加载成功（CPU Offload 模式）(scaling_factor: {self.vae_scaling_factor}, spatial_scale: {self.vae_scale_factor_spatial})")
        except Exception as e:
            logger.error(f"❌ VAE 加载失败: {e}")
            logger.error(f"   训练严格要求 VAE，程序退出")
            raise RuntimeError(f"VAE 加载失败！程序退出。错误: {e}")
        
        # 🔧 加载 T5 文本编码器（使用 CPU Offload 节省显存）
        logger.info("🔧 加载 T5 文本编码器...")
        try:
            self.tokenizer = T5Tokenizer.from_pretrained(
                model_path,
                subfolder="tokenizer",
            )
            self.text_encoder = T5EncoderModel.from_pretrained(
                model_path,
                subfolder="text_encoder",
                torch_dtype=torch.bfloat16
            ).to('cpu')  # ✅ 先放在 CPU 上
            self.text_encoder.requires_grad_(False)
            logger.info("✅ T5 文本编码器加载成功（CPU Offload 模式）")
        except Exception as e:
            logger.error(f"❌ T5 加载失败: {e}")
            logger.error(f"   训练严格要求 T5，程序退出")
            raise RuntimeError(f"T5 加载失败！程序退出。错误: {e}")
        
        # 冻结所有原有参数
        self.freeze_original_parameters()
        
        # 设置为训练模式（只有新增模块会训练），启用 Dropout（如果模型里有）和 LayerNorm/BatchNorm 的训练状态
        self.transformer.train()
        
        logger.info("✅ 模型加载完成，只有 Differ 模块可训练")
        
    def freeze_original_parameters(self):
        """冻结原有参数，只训练 Differ 模块"""
        total_params = 0
        trainable_params = 0
        
        for name, param in self.transformer.named_parameters():
            total_params += param.numel()
            
            # 只有 Differ 相关的参数可以训练
            if any(keyword in name for keyword in [
                'diff_attn.',       # Differ 模块内部参数
                'diff_attn_gate',   # 门控参数
            ]):
                param.requires_grad = True
                trainable_params += param.numel()
                logger.info(f"✅ 可训练参数: {name} - {param.shape}")
            else:
                param.requires_grad = False
        
        logger.info(f"📊 参数统计:")
        logger.info(f"   总参数: {total_params:,}")
        logger.info(f"   可训练参数: {trainable_params:,}")
        logger.info(f"   训练比例: {100*trainable_params/total_params:.2f}%")
        
        if trainable_params == 0:
            raise ValueError("❌ 没有找到可训练的 Differ 参数！请检查模型配置。")
            
    def setup_optimizer(self):
        """设置优化器，只优化可训练参数"""
        # 收集可训练参数
        trainable_params = [
            param for param in self.transformer.parameters() 
            if param.requires_grad
        ]
        
        if len(trainable_params) == 0:
            raise ValueError("❌ 没有可训练参数！")
            
        # 设置不同的学习率
        param_groups = []
        
        for name, param in self.transformer.named_parameters():
            if param.requires_grad:
                if 'diff_attn.' in name:
                    lr = self.config.get('diff_attn_lr', 2e-4)
                    param_groups.append({
                        'params': [param],
                        'lr': lr,
                        'weight_decay': self.config.get('weight_decay', 1e-5),
                        'name': name
                    })
                elif 'diff_attn_gate' in name:
                    lr = self.config.get('gate_lr', 1e-4)
                    param_groups.append({
                        'params': [param],
                        'lr': lr,
                        'weight_decay': 0.0,
                        'name': name
                    })
        
        self.optimizer = optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),  # 🔧 与原保持一致 (默认值)
            eps=1e-8
        )
        
        # 学习率调度器
        try:
            from transformers import get_cosine_schedule_with_warmup
            num_training_steps = self.config['num_epochs'] * self.config.get('num_batches_per_epoch', 100)
            num_warmup_steps = int(num_training_steps * 0.05)
            
            self.lr_scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
            logger.info(f"✅ 使用 Transformers Cosine Schedule (Warmup={num_warmup_steps})")
        except ImportError:
            self.lr_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.get('T_0', 500),
                T_mult=2,
                eta_min=1e-6
            )
        
        logger.info(f"✅ 优化器设置完成，共 {len(param_groups)} 个参数组")
        
    def train_step(self, batch: dict, batch_idx: int) -> float:
        """
        执行单个训练步骤 - 端到端扩散训练版本
        使用 Mask-Guided Diffusion Loss 优化 Differ
        """
        # ==================== 1. 获取数据 ====================
        logger.info(f"🔧 [1] 获取数据")
        
        # 🔧 获取 id_embeds（必须存在）
        id_embeds = batch.get('id_embeds', None)
        if id_embeds is None:
            logger.error(f"❌ id_embeds 不存在！")
            logger.error(f"💡 请检查数据加载器是否正确生成了人脸 ID 特征")
            raise RuntimeError("id_embeds 不存在，训练数据不完整！")
        
        batch_size = id_embeds.shape[0]
        id_embeds = id_embeds.to(self.device, dtype=self.dtype)
        logger.info(f"  1.1 id_embeds: {id_embeds.shape}")
        
        # 🔧 获取 vit_hidden_states（必须存在）
        vit_hidden_states = batch.get('vit_hidden_states', None)
        if vit_hidden_states is None:
            logger.error(f"❌ vit_hidden_states 不存在！")
            logger.error(f"💡 请检查数据加载器是否正确生成了 VIT 隐藏状态")
            raise RuntimeError("vit_hidden_states 不存在，训练数据不完整！")
        
        vit_hidden_states = [h.to(self.device, dtype=self.dtype) for h in vit_hidden_states]
        logger.info(f"  1.2 vit_hidden_states: {len(vit_hidden_states)}x{vit_hidden_states[0].shape}")
            
        # 🔧 获取 dense_masks（必须存在）
        dense_masks = batch.get('dense_masks', None)
        if dense_masks is None:
            logger.error(f"❌ dense_masks 不存在！")
            logger.error(f"💡 请检查数据加载器是否正确生成了 face mask")
            raise RuntimeError("dense_masks 不存在，训练数据不完整！")
        
        dense_masks = dense_masks.to(self.device, dtype=self.dtype)
        logger.info(f"  1.3 dense_masks: {dense_masks.shape}")
        
        logger.info(f"✅ [1] 数据获取完成")
        
        # ==================== 2. VAE 编码 ====================
        logger.info(f"🔧 [2] VAE 开始编码")
        
        # 2.1 检查真实视频帧是否存在
        if 'video_frames' not in batch or batch['video_frames'] is None:
            logger.error(f"❌ 未找到真实视频帧！")
            logger.error(f"💡 必须在数据加载器中提供 'video_frames' 字段")
            raise RuntimeError("video_frames 不存在，训练数据不完整！")
        
        # 2.2 检查 VAE 是否已加载
        if not (hasattr(self, 'vae') and self.vae is not None):
            logger.error(f"❌ VAE 编码器未加载！")
            logger.error(f"💡 请检查模型初始化")
            raise RuntimeError("VAE 未加载，无法进行编码！")
        
        logger.info(f"  2.1 ✅ VAE 已加载")
        logger.info(f"  2.2 ✅ video_frames 存在")
        
        # 2.3 执行 VAE 编码
        try:
            self.vae.to(self.device)
            
            # 获取 video_frames
            video_frames = batch['video_frames'].to(self.device, dtype=self.dtype)
            
            batch_size_check, raw_num_frames, C, H, W = video_frames.shape
            
            logger.info(f"  2.3 视频输入: {raw_num_frames}帧, {H}x{W}")
                
            # 🔧 直接使用 video_frames，转换为 VAE 所需格式
            # [B, T, C, H, W] -> [B, C, T, H, W]
            video_input = video_frames.permute(0, 2, 1, 3, 4)
                
            # VAE Encode，torch.no_grad() 禁用梯度计算
            with torch.no_grad():
                latents = self.vae.encode(video_input).latent_dist.sample()
                latents = latents * self.vae_scaling_factor  # [B, 16, T, 60, 90]，T=17->5
            
            # 1. video_latents: 作为去噪目标 [B, T, 16, H, W]
            video_latents = latents.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W] -> [B, T, C, H, W]
            
            # 2. image_latents: 作为参考条件 (Image Condition)
            # 🔧 完全按照原的方式构造 image_latents
            
            # 步骤1：取第一帧 [B, C, 1, H, W]
            image = video_input[:, :, :1].clone()
            
            # 步骤2：对第一帧添加噪声（跟train.py 中的 process_image 函数逻辑一样）
            image_noise_sigma = torch.normal(mean=-3.0, std=0.5, size=(batch_size,), device=self.device)
            image_noise_sigma = torch.exp(image_noise_sigma).to(dtype=image.dtype)
            noisy_image = torch.randn_like(image) * image_noise_sigma[:, None, None, None, None]
            input_image = image + noisy_image
            
            # 步骤3：VAE 编码第一帧
            with torch.no_grad():
                image_latent_dist = self.vae.encode(input_image).latent_dist
                image_latents = image_latent_dist.sample() * self.vae_scaling_factor  # [B, 16, 1, H, W]
            
            # 步骤4：转换维度 [B, 16, 1, H, W] -> [B, 1, 16, H, W]
            image_latents = image_latents.permute(0, 2, 1, 3, 4)  # [B, 1, 16, H, W]
            
            # 步骤5：Padding（其他帧填充0）
            T = video_latents.shape[1]
            padding_shape = (batch_size, T - 1, 16, video_latents.shape[3], video_latents.shape[4])
            latent_padding = image_latents.new_zeros(padding_shape)
            image_latents = torch.cat([image_latents, latent_padding], dim=1)  # [B, T, 16, H, W]
            
            # ✅ 强制转换为 bfloat16（.：先 float32 再 bfloat16）
            video_latents = video_latents.to(memory_format=torch.contiguous_format).float()
            video_latents = video_latents.to(dtype=self.dtype)  # [B, T, C, H, W]
            
            image_latents = image_latents.to(memory_format=torch.contiguous_format).float()
            image_latents = image_latents.to(dtype=self.dtype)  # [B, T, C, H, W]
            
            # 计算实际得到的 Latent 帧数
            actual_latent_frames = video_latents.shape[1]
            logger.info(f"  2.4 编码完成: {raw_num_frames}帧 -> {actual_latent_frames}帧 Latent")
            logger.info(f"      video_latents: {video_latents.shape}")
            logger.info(f"      image_latents: {image_latents.shape}")
            
            # 移回 CPU 释放显存
            self.vae.to('cpu')
            
            # 清理中间变量
            del video_frames, latents
                
        except Exception as e:
            logger.error(f"❌ VAE 编码失败: {e}")
            raise RuntimeError(f"VAE 编码失败！错误: {e}") from e
        
        logger.info(f"✅ [2] VAE 编码完成")
        
        # ==================== 3. T5 文本编码 ====================
        logger.info(f"🔧 [3] T5 开始编码")
        
        # 3.1 检查真实文本描述是否存在
        if 'text' not in batch or batch['text'] is None or len(batch['text']) == 0:
            logger.error(f"❌ 未找到真实文本描述！")
            logger.error(f"💡 必须在数据加载器中提供 'text' 字段")
            raise RuntimeError("text 不存在，训练数据不完整！")
        
        # 3.2 检查 T5 编码器是否已加载
        if not (hasattr(self, 'text_encoder') and self.text_encoder is not None and hasattr(self, 'tokenizer')):
            logger.error(f"❌ T5 文本编码器未加载！")
            logger.error(f"💡 请检查模型初始化")
            raise RuntimeError("T5 未加载，无法进行编码！")
        
        logger.info(f"  3.1 ✅ T5 已加载")
        
        # 获取文本并打印
        prompts = batch['text']
        logger.info(f"  3.2 ✅ text 存在 (共{len(prompts)}条)")
        for i, text in enumerate(prompts):
            # 截断长文本以便显示
            display_text = text[:80] + "..." if len(text) > 80 else text
            logger.info(f"      [{i}] {display_text}")
        
        # 3.3 执行 T5 编码
        try:
            self.text_encoder.to(self.device)
            
            with torch.no_grad():
                encoder_hidden_states = encode_prompt(
                    self.tokenizer,
                    self.text_encoder,
                    prompts,
                    num_videos_per_prompt=1,
                    max_sequence_length=226,
                    device=self.device,
                    dtype=self.dtype
                )
                encoder_hidden_states = encoder_hidden_states.to(dtype=self.dtype)
            
            logger.info(f"  3.3 编码完成: {encoder_hidden_states.shape}")
            
            # 移回 CPU 释放显存
            self.text_encoder.to('cpu')
                
        except Exception as e:
            logger.error(f"❌ T5 编码失败: {e}")
            raise RuntimeError(f"T5 编码失败！错误: {e}") from e
        
        logger.info(f"✅ [3] T5 编码完成")
        
        # ==================== 3.5 提取原始维度（用于 RoPE）====================
        # 🔧 在 padding 之前提取维度（与一致）
        batch_size, num_frames, num_channels, height, width = video_latents.shape
        logger.info(f"🔧 [3.5] 提取原始维度: batch_size={batch_size}, num_frames={num_frames}, height={height}, width={width}")
        
        # ==================== 3.6 Patch Size Padding（.）====================
        # 🔧 添加 patch_size_t padding 逻辑
        patch_size_t = self.model_config.patch_size_t if hasattr(self.model_config, "patch_size_t") else None
        ncopy = 0  # 初始化 ncopy
        if patch_size_t is not None:
            current_frames = video_latents.shape[1]
            ncopy = current_frames % patch_size_t
            
            if ncopy > 0:
                # 验证 padding 逻辑
                expected_frames = current_frames + ncopy
                if expected_frames % patch_size_t != 0:
                    raise RuntimeError(
                        f"Padding 逻辑错误！当前帧数 {current_frames} 加上余数 {ncopy} 得到 {expected_frames}，"
                        f"仍不能被 patch_size_t={patch_size_t} 整除。"
                    )
                
                # 复制第一帧 ncopy 次
                first_frame = video_latents[:, :1, :, :, :]  # [B, 1, 16, H, W]
                video_latents = torch.cat([first_frame.repeat(1, ncopy, 1, 1, 1), video_latents], dim=1)
                
                # 🔧 image_latents 补充 padding（与一致：在尾部追加）
                padding_shape = (video_latents.shape[0], video_latents.shape[1] - image_latents.shape[1], * video_latents.shape[2:])
                latent_padding = image_latents.new_zeros(padding_shape)
                image_latents = torch.cat([image_latents, latent_padding], dim=1)
                
                # 验证 padding 结果
                if video_latents.shape[1] % patch_size_t != 0:
                    raise RuntimeError(f"Padding 后验证失败！{video_latents.shape[1]} % {patch_size_t} != 0。")
        
        # ==================== 3.7 Image Condition Dropout ====================
        noised_image_dropout = self.config.get('noised_image_dropout', 0.05)
        if torch.rand(1).item() < noised_image_dropout:
            image_latents = torch.zeros_like(image_latents)
        
        # ==================== 4. Mask 转到 Latent 空间 ====================
        logger.info(f"🔧 [4] Mask 转到 Latent 空间")
        
        # 4.1 检查 Mask 是否存在且启用
        enable_mask_loss = self.config.get('enable_mask_loss', False)
        
        if not enable_mask_loss:
            logger.error(f"❌ Mask Loss 未启用！")
            logger.error(f"💡 请在配置中设置 enable_mask_loss=True")
            raise RuntimeError("Mask Loss 未启用，无法进行训练！")
        
        if dense_masks is None:
            logger.error(f"❌ dense_masks 为 None！")
            logger.error(f"💡 数据加载器未提供 Mask 数据")
            raise RuntimeError("dense_masks 不存在，训练数据不完整！")
        
        logger.info(f"  4.1 ✅ Mask Loss 已启用")
        logger.info(f"  4.2 ✅ 原始 Mask: {dense_masks.shape}")
        
        # 4.3 执行 Mask 转换
        # 调整维度 [B, T, H, W] -> [B, 1, T, H, W]
        dense_masks = dense_masks.unsqueeze(1).float()
        
        # 使用 resize_mask 转到 latent 空间
        from util.utils import resize_mask
        temp_video_latents = torch.zeros((batch_size, video_latents.shape[2], video_latents.shape[1], 
                                     video_latents.shape[3], video_latents.shape[4]), device=self.device)
        dense_masks_latent = resize_mask(dense_masks, temp_video_latents, process_first_frame_only=False)
        
        # 如果有 patch_size_t padding，mask 也要同步 padding
        if patch_size_t is not None and ncopy > 0:
            first_frame_mask = dense_masks_latent[:, :, :1, :, :]
            dense_masks_latent = torch.cat([first_frame_mask.repeat(1, 1, ncopy, 1, 1), dense_masks_latent], dim=2)
            assert dense_masks_latent.shape[2] == video_latents.shape[1], \
                f"Mask帧数不匹配！mask={dense_masks_latent.shape[2]}, video={video_latents.shape[1]}"
        
        # 扩展到所有通道并展平 [B, 1, T, H, W] -> [B, T*16*H*W]
        dense_masks_latent = dense_masks_latent.repeat(1, temp_video_latents.shape[1], 1, 1, 1)
        dense_masks_latent = dense_masks_latent.permute(0, 2, 1, 3, 4).float()
        dense_masks_latent = dense_masks_latent.reshape(batch_size, -1)
        
        # 统计 Mask 覆盖率
        mask_coverage = dense_masks_latent.mean().item()
        logger.info(f"  4.3 Latent Mask: {dense_masks_latent.shape}, 覆盖率: {mask_coverage:.1%}")
        
        logger.info(f"✅ [4] Mask 转换完成")
        
        # ==================== 5. 添加噪声 ====================
        logger.info(f"🔧 [5] 开始添加噪声")
        
        # 🔧 采样时间步（与一致：纯均匀分布）
        timesteps = torch.randint(
            0, self.scheduler.config.num_train_timesteps, (batch_size,), device=video_latents.device
        )
        timesteps = timesteps.long()
        
        logger.info(f"  5.1 timesteps: {timesteps.tolist()}")
        
        # Sample noise that will be added to the latents
        noise = torch.randn_like(video_latents)
        
        # 🔧 使用 scheduler.add_noise 添加噪声（与一致）
        noisy_video_latents = self.scheduler.add_noise(video_latents, noise, timesteps)
        
        logger.info(f"  5.2 noisy_video_latents: {noisy_video_latents.shape}")
            
        # 构造 I2V 输入（与一致）
        noisy_model_input = torch.cat([noisy_video_latents, image_latents], dim=2)
        noisy_model_input = noisy_model_input.to(dtype=self.dtype)
        
        logger.info(f"  5.3 noisy_model_input: {noisy_model_input.shape}, dtype: {noisy_model_input.dtype}")

        logger.info(f"✅ [5] 噪声添加完成")
        
        # ==================== 5.5 准备 RoPE ====================
        # 🔧 使用原始的 num_frames（padding 之前提取的）来准备 RoPE（与一致）
        logger.info(f"🔧 [5.5] 使用latent帧数 num_frames={num_frames} 准备 RoPE")
        
        rope_base_height = self.model_config.sample_height * self.vae_scale_factor_spatial
        rope_base_width = self.model_config.sample_width * self.vae_scale_factor_spatial
        
        image_rotary_emb = (
            prepare_rotary_positional_embeddings(
                height=height * self.vae_scale_factor_spatial,
                width=width * self.vae_scale_factor_spatial,
                num_frames=num_frames,
                vae_scale_factor_spatial=self.vae_scale_factor_spatial,
                patch_size=self.model_config.patch_size,
                patch_size_t=self.model_config.patch_size_t if hasattr(self.model_config, "patch_size_t") else None,
                attention_head_dim=self.model_config.attention_head_dim,
                device=self.device,
                base_height=rope_base_height,
                base_width=rope_base_width,
            )
            if self.model_config.use_rotary_positional_embeddings
            else None
        )
        
        # 🔧 关键修复：将 RoPE 转换为 bfloat16（与模型输入一致）
        if image_rotary_emb is not None:
            image_rotary_emb = (
                image_rotary_emb[0].to(dtype=self.dtype),
                image_rotary_emb[1].to(dtype=self.dtype)
            )
        
        # OFS 参数
        ofs_embed_dim = self.model_config.ofs_embed_dim if hasattr(self.model_config, "ofs_embed_dim") else None
        ofs_emb = None if ofs_embed_dim is None else noisy_model_input.new_full((1,), fill_value=2.0)
        
        # ==================== 6. DiT 前向传播 ====================
        logger.info(f"🔧 [6] DiT 前向传播 (包含 LFE + Differ)")
        
        # Predict the noise residual (与注释一致)
        model_output = self.transformer(
                hidden_states=noisy_model_input,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timesteps,
                ofs=ofs_emb,
                image_rotary_emb=image_rotary_emb,
                id_cond=id_embeds,
                id_vit_hidden=vit_hidden_states,
                return_dict=False
            )[0]
        
        logger.info(f"  6.1 model_output: {model_output.shape}, dtype: {model_output.dtype}")
        
        # 🔧 使用 scheduler.get_velocity 将 v 转换为 x₀（与一致）
        model_pred = self.scheduler.get_velocity(model_output, noisy_video_latents, timesteps)
        
        logger.info(f"  6.2 model_pred (转换后): {model_pred.shape}, dtype: {model_pred.dtype}")
        
        logger.info(f"✅ [6] DiT 前向传播完成")
        
        # ==================== 7. 计算损失 ====================
        logger.info(f"🔧 [7] 计算损失")
        
        # 🔧 计算时间步加权（与一致）
        alphas_cumprod = self.scheduler.alphas_cumprod[timesteps].to(device=self.device)
        weights = 1 / (1 - alphas_cumprod)
        while len(weights.shape) < len(model_pred.shape):
            weights = weights.unsqueeze(-1)
        
        logger.info(f"  7.1 时间步加权 weights: {weights.shape}")
        
        # 🔧 target 是干净的原始的 video_latents（与一致）
        target = video_latents
        
        logger.info(f"  7.2 target (video_latents): {target.shape}")
        logger.info(f"  7.3 model_pred: {model_pred.shape}")
        
        # 🔧 计算加权损失（与一致）
        loss = (weights * (model_pred - target) ** 2).reshape(batch_size, -1)
        
        # 7.4 应用 Mask 加权
        if dense_masks_latent is None:
            logger.error(f"❌ dense_masks_latent 为 None！")
            logger.error(f"💡 Mask 转换步骤失败或被跳过")
            raise RuntimeError("dense_masks_latent 不存在，无法计算 Mask 加权损失！")
            
        # 验证维度匹配
        assert loss.shape == dense_masks_latent.shape, \
            f"维度不匹配！loss: {loss.shape}, dense_masks_latent: {dense_masks_latent.shape}"
        
        # 计算 Mask 加权损失（与的 mask loss 逻辑一致）
        loss_diffusion = (loss * dense_masks_latent).sum() / dense_masks_latent.sum()
            
        mask_coverage = dense_masks_latent.mean().item()
        logger.info(f"  7.4 Mask 加权损失: {loss_diffusion.item():.6f}, 覆盖率: {mask_coverage:.1%}")
        
        # 7.5 添加正则化
        regularization = torch.tensor(0.0, device=loss_diffusion.device, dtype=torch.float32)
        for name, param in self.transformer.named_parameters():
            if 'diff_attn' in name and param.requires_grad:
                regularization += (param.float() ** 2).mean()
        
        # 7.6 总损失
        loss = loss_diffusion + 0.0001 * regularization
        
        logger.info(f"  7.5 正则化: {regularization.item():.6f}")
        logger.info(f"  7.6 总损失: {loss.item():.6f}")
        
        logger.info(f"✅ [7] 损失计算完成")
    
        # ==================== 8. 反向传播 ====================
        logger.info(f"🔧 [8] 反向传播")
    
        # 🔧 梯度累积：Loss 除以累积步数
        accum_steps = self.config.get('gradient_accumulation_steps', 1)
        loss = loss / accum_steps
        
        loss.backward()
    
        # 只有在累积步数到达时才更新
        if (batch_idx + 1) % accum_steps == 0:
            # 梯度裁剪
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.transformer.parameters() if p.requires_grad],
                max_norm=1.0
            )
            
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f"⚠️ 梯度异常 Norm={grad_norm.item()}，跳过此步更新")
                self.optimizer.zero_grad()
                return loss.item() * accum_steps
            
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            
            current_lr = self.lr_scheduler.get_last_lr()[0]
            logger.info(f"  8.1 参数已更新, loss={loss.item() * accum_steps:.6f}, lr={current_lr:.2e}")
            logger.info(f"✅ [8] 反向传播完成")
        else:
            current_step = (batch_idx % accum_steps) + 1
            logger.info(f"  8.1 梯度累积中: {current_step}/{accum_steps}")
            logger.info(f"✅ [8] 反向传播完成 (梯度已累积，等待更新)")
        
        return loss.item() * accum_steps

    def save_checkpoint(self, epoch: int, save_dir: str, filename: str = None, best_loss: float = None):
        """保存检查点 - 只保存可训练的参数"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 只保存 diff_attn 相关的参数（包括 buffer）
        diff_attn_state = {}
        
        # 1. 保存可训练参数 (Weights & Bias)
        for name, param in self.transformer.named_parameters():
            if param.requires_grad:
                diff_attn_state[name] = param.data.cpu()
        
        # 2. 保存相关的 Buffers (Running Mean/Var for BN)
        # 这一步至关重要，否则 BN 层在推理时会失效！
        for name, buffer in self.transformer.named_buffers():
            if "diff_attn" in name:
                diff_attn_state[name] = buffer.data.cpu()
        
        checkpoint = {
            'epoch': epoch,
            'diff_attn_state_dict': diff_attn_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'config': self.config,
            'best_loss': best_loss  # 🔧 保存best_loss用于恢复训练
        }
        
        if filename is None:
            filename = f'Differ_epoch_{epoch+1}.pt'  # epoch+1 因为epoch从0开始
            
        save_path = os.path.join(save_dir, filename)
        torch.save(checkpoint, save_path)
        logger.info(f"💾 检查点已保存到: {save_path}")
        
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点，返回 (start_epoch, best_loss)"""
        if not os.path.exists(checkpoint_path):
            logger.warning(f"⚠️ 检查点不存在: {checkpoint_path}")
            return 0, float('inf')
            
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载 diff_attn 参数
        missing_keys = []
        transformer_state_dict = self.transformer.state_dict()
        
        # 遍历检查点中保存的参数
        for name, param_data in checkpoint['diff_attn_state_dict'].items():
            # 如果参数名在模型参数列表中，则直接更新参数
            if name in transformer_state_dict:
                transformer_state_dict[name].copy_(param_data.to(self.device))
                logger.debug(f"✅ 已加载参数: {name}")
            else:
                # 如果检查点中的参数在当前模型中不存在，将其加入 missing_keys 列表
                missing_keys.append(name) 
                
        if missing_keys:
            logger.warning(f"⚠️ 缺少以下参数: {missing_keys}")
            
        # 加载优化器和调度器状态
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        epoch = checkpoint['epoch']
        best_loss = checkpoint.get('best_loss', float('inf'))  # 🔧 加载best_loss
        logger.info(f"✅ 检查点加载完成，已完成第{epoch+1}轮，将从第{epoch+2}轮继续训练")
        logger.info(f"   - 当前最佳损失: {best_loss:.6f}")
        return epoch + 1, best_loss  # 返回下一轮的epoch编号和best_loss

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Differ Training Script - 差分注意力模块训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 从头开始训练（启用 Differ，默认间隔20层）
  python train_Differ.py --enable_Differ
  
  # 自定义 Differ 注入间隔（每10层注入一次）
  python train_Differ.py --enable_Differ --diffattn_interval 10
  
  # 从检查点恢复训练
  python train_Differ.py --enable_Differ --resume_from_checkpoint /path/to/checkpoint.pt
  
  # 完整参数示例
  python train_Differ.py --enable_Differ --diffattn_interval 15 --batch_size 1 --num_epochs 50
        """
    )
    
    # 🔧 恢复训练配置 - 核心参数
    parser.add_argument(
        '--resume_from_checkpoint', 
        type=str, 
        default=None,
        help='指定检查点文件路径来恢复训练。如果不提供此参数，将从头开始训练。'
    )
    
    # 可选：其他常用参数（保持默认值，但允许命令行覆盖）
    parser.add_argument('--batch_size', type=int, default=1, help='批次大小 (默认: 1)')
    parser.add_argument('--num_epochs', type=int, default=30, help='训练轮数 (默认: 30，针对2000样本优化)')
    parser.add_argument('--diff_attn_lr', type=float, default=3e-4, help='Differ 学习率 (默认: 3e-4，新增模块需要较大学习率)')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='梯度累积步数 (默认: 4)')
    parser.add_argument('--diffattn_interval', type=int, default=20, help='Differ 注入间隔 - 每N层注入一次 (默认: 20)')
    
    # 🔧 新增：Differ 控制参数
    parser.add_argument(
        '--enable_Differ', 
        action='store_true',  # 如果指定此参数，值为 True；否则为 False
        help='是否启用 Differ 模块 (默认: False，需要显式指定 --enable_Differ 来启用)'
    )
    
    return parser.parse_args()

def main():
    """主训练流程"""
    # 🔧 解析命令行参数
    args = parse_args()
    
    # 🔍 调试：显示解析的参数
    logger.info("=" * 60)
    logger.info("🔍 命令行参数解析结果:")
    logger.info(f"   --resume_from_checkpoint: {args.resume_from_checkpoint}")
    logger.info(f"   --batch_size: {args.batch_size}")
    logger.info(f"   --num_epochs: {args.num_epochs}")
    logger.info(f"   --gradient_accumulation_steps: {args.gradient_accumulation_steps}")
    logger.info(f"   --diffattn_interval: {args.diffattn_interval}")
    logger.info(f"   --enable_Differ: {args.enable_Differ}")
    logger.info("=" * 60)
    
    config = {
        # 模型配置
        'model_path': 'ckpts',  # 你的模型权重路径
        'diff_attn_lr': args.diff_attn_lr,    # Differ 学习率
        'gradient_accumulation_steps': args.gradient_accumulation_steps, # 梯度累积
        'gate_lr': 1e-4,             # 门控参数学习率（新增模块，与主模块同量级）
        'weight_decay': 5e-4,        # 🔧 2000样本需要更强的正则化防止过拟合
        'T_0': 1000,                 # 余弦退火周期
        'batch_size': args.batch_size,             # 48G显存建议从1开始
        'num_epochs': args.num_epochs,
        'save_every': 1,             # 每1轮保存一次（保留历史）
        'save_dir': './checkpoints/Differ',
        
        # 🔧 视频数据配置
        'data_dir': 'data/Differ',    # 视频数据目录
        'max_num_frames': 13,                # 🔑 原始视频帧数（13帧 -> VAE编码后4帧，17-5，9-3）
        'num_workers': 0,                    # 数据加载进程数(避免CUDA冲突)
        'debug_mode': True,                  # 启用调试模式输出详细信息
        'noised_image_dropout': 0.05,        # 🔧 Image Condition Dropout 概率（.）
        'enable_mask_loss': True,            # 🔧 是否启用Mask加权Loss
        
        # 🔧 Differ 控制 - 从命令行参数获取
        'enable_Differ': args.enable_Differ,
        'diffattn_interval': args.diffattn_interval,  # Differ 注入间隔
        
        # 恢复训练配置 - 从命令行参数获取
        'resume_from_checkpoint': args.resume_from_checkpoint,
    }
    
    # 🔧 根据配置设置日志级别
    if config.get('debug_mode', False):
        logger.setLevel(logging.DEBUG)
        logging.getLogger('video_data_loader').setLevel(logging.DEBUG)
        logger.info("🔧 启用全局 DEBUG 模式")
    
    # 创建训练器
    trainer = DifferTrainer(config)
    
    # 🔄 检查是否从检查点恢复训练
    start_epoch = 0
    best_loss = float('inf')  # 初始化best_loss
    logger.info("=" * 60)
    logger.info("🔍 检查点恢复逻辑调试:")
    logger.info(f"   config.get('resume_from_checkpoint'): {config.get('resume_from_checkpoint')}")
    
    if config.get('resume_from_checkpoint'):
        checkpoint_path = config['resume_from_checkpoint']
        logger.info(f"🔄 检测到检查点参数: {checkpoint_path}")
        logger.info(f"🔍 检查文件是否存在: {os.path.exists(checkpoint_path)}")
        
        if os.path.exists(checkpoint_path):
            logger.info(f"✅ 检查点文件存在，开始加载...")
            start_epoch, best_loss = trainer.load_checkpoint(checkpoint_path)
            logger.info(f"🎯 恢复成功！将从第 {start_epoch + 1} 轮开始继续训练")
        else:
            logger.error(f"❌ 检查点文件不存在: {checkpoint_path}")
            logger.info("💡 请检查路径是否正确，或者去掉 --resume_from_checkpoint 参数从头训练")
            return
    else:
        logger.info("📝 未指定检查点参数，从头开始训练...")
        
    logger.info(f"🔍 最终 start_epoch 值: {start_epoch}")
    logger.info(f"🔍 最终 best_loss 值: {best_loss:.6f}")
    logger.info("=" * 60)
    
    logger.info("🎯 Differ 模块训练开始！")
    logger.info("📝 训练配置:")
    for key, value in config.items():
        logger.info(f"   {key}: {value}")
    
    # 🔧 检查数据目录是否存在
    if not os.path.exists(config['data_dir']):
        logger.error(f"❌ 数据目录不存在: {config['data_dir']}")
        logger.error(f"💡 请创建数据目录并放入训练数据后重新运行")
        raise FileNotFoundError(f"数据目录不存在: {config['data_dir']}")
    
    try:
        # 设置调试模式
        if config.get('debug_mode', False):
            logging.getLogger('video_data_loader').setLevel(logging.DEBUG)
            logger.info("🔧 启用调试模式，将输出详细的数据处理信息")
        
        # 🔧 创建视频数据加载器
        logger.info("🔧 创建视频数据加载器...")
        logger.info(f"   - 原始视频帧数: {config['max_num_frames']}")
        logger.info(f"   - 预期 VAE Latent 帧数: {1 + (config['max_num_frames'] - 1) // 4}")
        
        full_dataloader = create_video_dataloader(
            data_dir=config['data_dir'],
            model_path=config['model_path'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'],
            device=trainer.device,
            dtype=torch.float32,
            num_frames=config['max_num_frames']
        )
        
        train_dataloader = full_dataloader
        
        # 📊 数据加载器统计信息
        logger.info(f"✅ 数据加载器创建成功")
        logger.info(f"📊 数据集统计:")
        logger.info(f"   - 总样本数: {len(full_dataloader.dataset)}")
        logger.info(f"   - Batch大小: {config['batch_size']}")
        logger.info(f"   - 总Batch数: {len(train_dataloader)}")
        
        # 🔧 根据实际批次数重新设置 LR Scheduler
        try:
            from transformers import get_cosine_schedule_with_warmup
            num_training_steps = config['num_epochs'] * len(train_dataloader)
            num_warmup_steps = int(num_training_steps * 0.05)
            
            trainer.lr_scheduler = get_cosine_schedule_with_warmup(
                trainer.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
            logger.info(f"✅ LR Scheduler 已更新: 总步数={num_training_steps}, Warmup步数={num_warmup_steps}")
        except ImportError:
            pass # 如果没有transformers库，就保持原样
        
    except Exception as e:
        logger.error(f"❌ 数据加载器创建失败: {e}")
        logger.error(f"💡 请检查数据目录和配置后重新运行")
        raise RuntimeError(f"数据加载器创建失败: {e}") from e
    
    # 训练循环
    # best_loss 已在前面根据是否加载检查点进行初始化
    from tqdm import tqdm # 引入进度条
    
    # 🔄 如果从检查点恢复，调整epoch范围
    total_epochs = config['num_epochs']
    if start_epoch > 0:
        logger.info(f"📊 训练计划:")
        logger.info(f"   - 已完成轮次: {start_epoch}")
        logger.info(f"   - 剩余轮次: {total_epochs - start_epoch}")
        logger.info(f"   - 目标总轮次: {total_epochs}")
    
    for epoch in range(start_epoch, total_epochs):
        logger.info(f"\n🚀 开始 Epoch {epoch+1}/{config['num_epochs']}")
        
        epoch_loss = 0.0
        num_batches = 0
        valid_batches = 0
        skipped_batches = 0  # 🔧 统计跳过的样本数
        
        # 使用 tqdm 包装 dataloader
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}", unit="batch")
        
        # 🔧 使用正常的 for 循环，collate_fn 现在返回 None 而不是抛出异常
        for batch_idx, batch in enumerate(pbar):
            # 检查 batch 是否为 None（collate_fn 返回 None 表示所有样本失败）
            if batch is None:
                logger.warning(f"⚠️ 批次 {batch_idx} 数据为 None（人脸检测失败），跳过")
                skipped_batches += 1
                continue
                
            try:
                # 训练步骤
                loss = trainer.train_step(batch, batch_idx)
                
                # 记录有效 loss
                epoch_loss += loss
                valid_batches += 1
                
                # 更新进度条显示
                current_lr = trainer.optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    "loss": f"{loss:.4f}",
                    "lr": f"{current_lr:.2e}"
                })
                    
            except Exception as e:
                logger.error(f"❌ 批次 {batch_idx} 训练失败: {e}")
                continue
            
            num_batches += 1
        
        # Epoch统计
        if valid_batches > 0:
            avg_loss = epoch_loss / valid_batches
            total_attempted = num_batches + skipped_batches
            logger.info(f"✅ Epoch {epoch+1} 训练完成")
            logger.info(f"   - 总样本数: {total_attempted}")
            logger.info(f"   - 训练成功: {valid_batches}")
            logger.info(f"   - 跳过样本: {skipped_batches} ({skipped_batches/total_attempted*100:.2f}%)" if skipped_batches > 0 else "   - 跳过样本: 0")
            logger.info(f"   - 训练损失: {avg_loss:.6f}")
            
            # 🔧 不进行验证，直接使用训练损失保存最佳模型
            if avg_loss < best_loss:
                best_loss = avg_loss
                logger.info(f"🎉 发现更好模型！训练损失: {avg_loss:.6f}")
                best_save_dir = config['save_dir'] + "_best"
                os.makedirs(best_save_dir, exist_ok=True)
                
                # 🔧 删除旧的最佳权重文件（best目录只保留一个最新的）
                import glob
                old_best_files = glob.glob(os.path.join(best_save_dir, "Differ_epoch_*.pt"))
                for old_file in old_best_files:
                    try:
                        os.remove(old_file)
                        logger.info(f"🗑️  删除旧的最佳权重: {os.path.basename(old_file)}")
                    except Exception as e:
                        logger.warning(f"⚠️ 删除旧权重失败: {e}")
                
                # 保存新的最佳权重，文件名包含epoch编号
                trainer.save_checkpoint(epoch, best_save_dir, filename=f'Differ_epoch_{epoch+1}.pt', best_loss=best_loss)
                    
        else:
            logger.warning(f"⚠️ Epoch {epoch+1} 没有有效批次数据")
        
        # 定期保存检查点 (每1轮保存，不覆盖，保留历史)
        if (epoch + 1) % config['save_every'] == 0:
            trainer.save_checkpoint(epoch, config['save_dir'], filename=None, best_loss=best_loss)  # None会使用默认的epoch命名
    
    logger.info("🎉 训练完成！")
    logger.info(f"📊 最佳损失: {best_loss:.6f}")

if __name__ == "__main__":
    main()
