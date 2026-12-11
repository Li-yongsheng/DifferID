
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

class cfcaTrainer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16
        self.setup_model()
        self.setup_optimizer()
        
    def setup_model(self):
        """设置模型，只训练 cfca 模块"""
        logger.info("🚀 加载 ConsisID 模型并启用 cfca...")
        
        # 加载预训练模型
        model_path = self.config.get('model_path', 'ckpts')
        
        # 🔧 加载 Scheduler（扩散调度器）
        from diffusers import CogVideoXDPMScheduler
        self.scheduler = CogVideoXDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
        logger.info("✅ Scheduler (扩散调度器) 加载成功")
        
        # 创建 Transformer，启用 cfca
        transformer_kwargs = {
            'torch_dtype': torch.bfloat16,
            'is_train_face': True,          # ✅ 启用 LFE
            'enable_cfca': self.config.get('enable_cfca', False),  # 🔧 从配置读取
            'cfca_chunk_size': self.config.get('cfca_chunk_size', 3),
            'cfca_ar_scale': self.config.get('cfca_ar_scale', 0.2),
            'cfca_num_heads': self.config.get('cfca_num_heads', 8),
            'cfca_ff_dim': self.config.get('cfca_ff_dim', 2048),
            'cfca_num_layers': self.config.get('cfca_num_layers', 6),
            'cfca_patch_h': self.config.get('cfca_patch_h', 4),
            'cfca_patch_w': self.config.get('cfca_patch_w', 6),
            'is_kps': False,
            'LFE_num_querie': 32,
            'LFE_output_dim': 2048,
            'cross_attn_interval': 2,
        }
        
        self.transformer = ConsisIDTransformer3DModel.from_pretrained_cus(
            model_path,
            subfolder="transformer",
            transformer_additional_kwargs=transformer_kwargs,
        ).to(self.device, dtype=self.dtype)

        # 🔧 输出 cfca 状态
        if self.config.get('enable_cfca', False):
            logger.info("✅ cfca 已启用")
        else:
            logger.warning("⚠️ cfca 未启用（如需启用，请添加 --enable_cfca 参数）")
        
        # 🔧 启用梯度检查点以节省显存
        self.transformer.enable_gradient_checkpointing()
        logger.info("✅ 已启用梯度检查点 (Gradient Checkpointing)")
        
        # 🔧 存储模型配置常量
        self.model_config = self.transformer.config

        # ==================== 模型结构验证 ====================
        has_lfe = hasattr(self.transformer, 'local_facial_extractor')
        has_pca = hasattr(self.transformer, 'perceiver_cross_attention')
        
        # 🔧 验证：cfca 模块（关键！）
        has_cfca = hasattr(self.transformer, 'cfca_auto_regressive_transformer') and \
                  hasattr(self.transformer, 'cfca_ar_cross_attention') and \
                  self.transformer.cfca_auto_regressive_transformer is not None and \
                  self.transformer.cfca_ar_cross_attention is not None
        
        if has_cfca:
            logger.info(f"✅ [结构验证] cfca 模块初始化成功")
            logger.info(f"   - AutoRegressiveTransformer: ✓")
            logger.info(f"   - ARCrossAttention: ✓")
            logger.info(f"   - enable_cfca flag: {self.transformer.enable_cfca}")
        else:
            logger.error(f"❌ [结构验证] cfca 模块未启用！")
            logger.error(f"   请检查 --enable_cfca 参数是否正确传递")
            raise RuntimeError("cfca 模块未正确初始化！训练将无法进行。")
        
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
            ).to('cpu')
            self.vae.requires_grad_(False)
            self.vae.enable_slicing()
            self.vae.enable_tiling()
            self.vae_scaling_factor = getattr(self.vae.config, 'scaling_factor', 0.476986)
            self.vae_scale_factor_spatial = 2 ** (len(self.vae.config.block_out_channels) - 1)
            logger.info(f"✅ VAE 加载成功（CPU Offload 模式）(scaling_factor: {self.vae_scaling_factor}, spatial_scale: {self.vae_scale_factor_spatial})")
        except Exception as e:
            logger.error(f"❌ VAE 加载失败: {e}")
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
            ).to('cpu')
            self.text_encoder.requires_grad_(False)
            logger.info("✅ T5 文本编码器加载成功（CPU Offload 模式）")
        except Exception as e:
            logger.error(f"❌ T5 加载失败: {e}")
            raise RuntimeError(f"T5 加载失败！程序退出。错误: {e}")
        
        # 冻结所有原有参数
        self.freeze_original_parameters()
        
        # 设置为训练模式
        self.transformer.train()
        
        logger.info("✅ 模型加载完成，只有 cfca 模块可训练")
        
    def freeze_original_parameters(self):
        """冻结原有参数，只训练 cfca 模块"""
        total_params = 0
        trainable_params = 0
        
        for name, param in self.transformer.named_parameters():
            total_params += param.numel()
            
            # 只有 cfca 相关的参数可以训练
            if any(keyword in name for keyword in [
                'cfca_auto_regressive_transformer.',
                'cfca_ar_cross_attention.',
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
            raise ValueError("❌ 没有找到可训练的 cfca 参数！请检查模型配置。")
            
    def setup_optimizer(self):
        """设置优化器，只优化可训练参数"""
        # 收集可训练参数
        trainable_params = [
            param for param in self.transformer.parameters() 
            if param.requires_grad
        ]
        
        if len(trainable_params) == 0:
            raise ValueError("❌ 没有可训练参数！")
        
        # cfca 模块使用统一学习率
        cfca_lr = self.config.get('cfca_lr', 2e-4)
        
        # 创建优化器
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=cfca_lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.config.get('weight_decay', 1e-5),
        )
        
        # 设置学习率调度器
        try:
            from transformers import get_cosine_schedule_with_warmup
            num_training_steps = self.config['num_epochs'] * self.config.get('num_batches_per_epoch', 100)
            # 🔧 增加 warmup 比例到 15%（cfca 是新模块，需要更长 warmup）
            num_warmup_steps = int(num_training_steps * 0.15)
            
            self.lr_scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
            logger.info(f"✅ 使用 Transformers Cosine Schedule (Warmup={num_warmup_steps}, 占比15%)")
        except ImportError:
            self.lr_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.get('T_0', 500),
                T_mult=2,
                eta_min=1e-6
            )
        
        logger.info(f"✅ 优化器设置完成，学习率={cfca_lr}")
        
    def train_step(self, batch: dict, batch_idx: int) -> float:
        """
        执行单个训练步骤 - 端到端扩散训练版本
        使用全局扩散损失优化 cfca
        """
        # ==================== 1. 获取数据 ====================
        logger.info(f"🔧 [1] 获取数据")
        
        # 🔧 获取 id_embeds（必须存在）
        id_embeds = batch.get('id_embeds', None)
        if id_embeds is None:
            raise RuntimeError("id_embeds 不存在，训练数据不完整！")
        
        batch_size = id_embeds.shape[0]
        id_embeds = id_embeds.to(self.device, dtype=self.dtype)
        
        vit_hidden_states = batch.get('vit_hidden_states', None)
        if vit_hidden_states is None:
            raise RuntimeError("vit_hidden_states 不存在，训练数据不完整！")
        
        vit_hidden_states = [h.to(self.device, dtype=self.dtype) for h in vit_hidden_states]
        
        logger.info(f"✅ [1] 数据获取完成")
        
        # ==================== 2. VAE 编码 ====================
        logger.info(f"🔧 [2] VAE 开始编码")
        
        # 检查 video_frames 是否存在
        if 'video_frames' not in batch or batch['video_frames'] is None:
            logger.error(f"❌ 未找到视频帧数据！")
            raise RuntimeError("video_frames 不存在，训练数据不完整！")
        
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
            # 🔧 完全按照原作者的方式构造 image_latents
            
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
            
            # ✅ 强制转换为 bfloat16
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
        
        try:
            # 🔧 T5 移到 GPU（临时）
            self.text_encoder.to(self.device)
            
            # 3.3 编码真实文本描述
            prompts = batch['text']
            logger.info(f"  3.2 文本描述: {prompts[0][:50]}...")
            
            # 使用 encode_prompt 编码文本
            with torch.no_grad():
                encoder_hidden_states = encode_prompt(
                    self.tokenizer, 
                    self.text_encoder, 
                    prompts,
                    num_videos_per_prompt=1,
                    device=self.device,
                    dtype=self.dtype
                )
            
            logger.info(f"  3.3 encoder_hidden_states: {encoder_hidden_states.shape}, dtype: {encoder_hidden_states.dtype}")
            
            # 移回 CPU 释放显存
            self.text_encoder.to('cpu')
                
        except Exception as e:
            logger.error(f"❌ T5 编码失败: {e}")
            raise RuntimeError(f"T5 编码失败！错误: {e}") from e
        
        logger.info(f"✅ [3] T5 编码完成")
        
        # ==================== 3.5 提取原始维度（用于 RoPE）====================
        # 🔧 在 padding 之前提取维度
        batch_size, num_frames, num_channels, height, width = video_latents.shape
        logger.info(f"🔧 [3.5] 提取原始维度: batch_size={batch_size}, num_frames={num_frames}, height={height}, width={width}")
        
        # ==================== 3.6 Patch Size Padding====================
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
                
                # 🔧 image_latents 补充 padding（与作者一致：在尾部追加）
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
        
        # ==================== 4. 添加噪声 ====================
        logger.info(f"🔧 [4] 开始添加噪声")
        
        # 🔧 采样时间步
        timesteps = torch.randint(
            0, self.scheduler.config.num_train_timesteps, (batch_size,), device=video_latents.device
        )
        timesteps = timesteps.long()
        
        logger.info(f"  4.1 timesteps: {timesteps.tolist()}")
        
        # Sample noise that will be added to the latents
        noise = torch.randn_like(video_latents)
        
        # 🔧 使用 scheduler.add_noise 添加噪声
        noisy_video_latents = self.scheduler.add_noise(video_latents, noise, timesteps)
        
        logger.info(f"  4.2 noisy_video_latents: {noisy_video_latents.shape}")
            
        # 构造 I2V 输入
        noisy_model_input = torch.cat([noisy_video_latents, image_latents], dim=2)
        noisy_model_input = noisy_model_input.to(dtype=self.dtype)
        
        logger.info(f"  4.3 noisy_model_input: {noisy_model_input.shape}, dtype: {noisy_model_input.dtype}")

        logger.info(f"✅ [4] 噪声添加完成")
        
        # ==================== 4.5 准备 RoPE ====================
        # 🔧 使用原始的 num_frames（padding 之前提取的）来准备 RoPE
        logger.info(f"🔧 [4.5] 使用latent帧数 num_frames={num_frames} 准备 RoPE")
        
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
        
        # ==================== 5. DiT 前向传播 ====================
        logger.info(f"🔧 [5] DiT 前向传播 (包含 LFE + cfca)")
        
        # Predict the noise residual (与作者注释一致)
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
        
        logger.info(f"  5.1 model_output: {model_output.shape}, dtype: {model_output.dtype}")
        
        # 🔧 使用 scheduler.get_velocity 将 v 转换为 x₀
        model_pred = self.scheduler.get_velocity(model_output, noisy_video_latents, timesteps)
        
        logger.info(f"  5.2 model_pred (转换后): {model_pred.shape}, dtype: {model_pred.dtype}")
        
        logger.info(f"✅ [5] DiT 前向传播完成")
        
        # ==================== 6. 计算损失（全局损失，不使用 mask）====================
        logger.info(f"🔧 [6] 计算损失")
        
        # 🔧 计算时间步加权
        alphas_cumprod = self.scheduler.alphas_cumprod[timesteps].to(device=self.device)
        weights = 1 / (1 - alphas_cumprod)
        while len(weights.shape) < len(model_pred.shape):
            weights = weights.unsqueeze(-1)
        
        logger.info(f"  6.1 时间步加权 weights: {weights.shape}")
        
        # 🔧 target 是干净的原始的 video_latents
        target = video_latents
        
        logger.info(f"  6.2 target (video_latents): {target.shape}")
        logger.info(f"  6.3 model_pred: {model_pred.shape}")
        
        # 🔧 计算加权损失
        loss = (weights * (model_pred - target) ** 2).reshape(batch_size, -1)
        
        # 🔧 全局平均损失（不使用 mask，直接 mean）
        loss_diffusion = loss.mean()
        
        logger.info(f"  6.4 全局平均损失: {loss_diffusion.item():.6f}")
        
        # 6.5 添加正则化
        regularization = torch.tensor(0.0, device=loss_diffusion.device, dtype=torch.float32)
        for name, param in self.transformer.named_parameters():
            if 'cfca_' in name and param.requires_grad:
                regularization += (param.float() ** 2).mean()
        
        # 6.6 总损失
        loss = loss_diffusion + 0.0001 * regularization
        
        logger.info(f"  6.5 正则化: {regularization.item():.6f}")
        logger.info(f"  6.6 总损失: {loss.item():.6f}")
        
        logger.info(f"✅ [6] 损失计算完成")
    
        # ==================== 7. 反向传播 ====================
        logger.info(f"🔧 [7] 反向传播")
    
        # 🔧 梯度累积：Loss 除以累积步数
        accum_steps = self.config.get('gradient_accumulation_steps', 1)
        loss = loss / accum_steps
        
        loss.backward()
    
        # 只有在累积步数到达时才更新
        if (batch_idx + 1) % accum_steps == 0:
            # 🔧 梯度裁剪（增强到 0.5 以防止梯度爆炸）
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in self.transformer.parameters() if p.requires_grad],
                max_norm=0.5
            )
            
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.warning(f"⚠️ 梯度异常 Norm={grad_norm.item()}，跳过此步更新")
                self.optimizer.zero_grad()
                return 0.0  # 🔧 [修复] 返回 0 而不是 nan，避免污染 epoch_loss
            
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()
            
            logger.info(f"  7.1 ✅ 梯度裁剪: {grad_norm.item():.4f}")
            logger.info(f"  7.2 ✅ 参数更新完成")
        
        logger.info(f"✅ [7] 反向传播完成")
        
        return loss.item() * accum_steps  # 返回原始 loss 值
        
    def train(self, dataloader):
        """训练循环"""
        num_epochs = self.config['num_epochs']
        save_dir = self.config['save_dir']
        save_every = self.config.get('save_every', 1)
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 🔧 恢复训练的起始轮次
        start_epoch = self.config.get('start_epoch', 0)
        best_loss = self.config.get('best_loss', float('inf'))
        
        for epoch in range(start_epoch, num_epochs):
            epoch_loss = 0.0
            valid_batches = 0
            skipped_batches = 0
            self.transformer.train()
            
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}", unit="batch")
            
            for batch_idx, batch in enumerate(progress_bar):
                # 检查 batch 是否为 None（collate_fn 返回 None 表示所有样本失败）
                if batch is None:
                    logger.warning(f"⚠️ 批次 {batch_idx} 数据为 None（人脸检测失败），跳过")
                    skipped_batches += 1
                    continue
                    
                try:
                    # 执行训练步骤（train_step 已包含反向传播和参数更新）
                    loss = self.train_step(batch, batch_idx)
                    
                    # 🔧 [修复] 检查 loss 是否为 nan，如果是则跳过该样本
                    if torch.isnan(torch.tensor(loss)) or torch.isinf(torch.tensor(loss)):
                        logger.warning(f"⚠️ 批次 {batch_idx} 返回异常损失 (nan/inf)，跳过")
                        skipped_batches += 1
                        continue
                    
                    # 记录有效 loss
                    epoch_loss += loss
                    valid_batches += 1
                    
                    # 更新进度条
                    current_lr = self.optimizer.param_groups[0]['lr']
                    progress_bar.set_postfix({
                        'loss': f"{loss:.4f}",
                        'lr': f"{current_lr:.2e}"
                    })
                    
                except Exception as e:
                    logger.error(f"❌ 批次 {batch_idx} 训练失败: {e}")
                    continue
            
            # Epoch统计
            if valid_batches > 0:
                avg_loss = epoch_loss / valid_batches
                current_lr = self.lr_scheduler.get_last_lr()[0]
                logger.info(f"\n")
                logger.info(f"=" * 60)
                logger.info(f"📊 Epoch {epoch+1}/{num_epochs} 完成")
                logger.info(f"   - 有效批次: {valid_batches}")
                logger.info(f"   - 跳过批次: {skipped_batches}")
                logger.info(f"   - 平均损失: {avg_loss:.6f}")
                logger.info(f"   - 最佳损失: {best_loss:.6f}")
                logger.info(f"   - 当前学习率: {current_lr:.2e}")
                logger.info(f"=" * 60)
                
                # 🔧 保存最佳模型
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    logger.info(f"🎉 发现更好模型！训练损失: {avg_loss:.6f}")
                    best_save_dir = save_dir + "_best"
                    os.makedirs(best_save_dir, exist_ok=True)
                    
                    # 🔧 删除旧的最佳权重文件（best目录只保留一个最新的）
                    import glob
                    old_best_files = glob.glob(os.path.join(best_save_dir, "cfca_epoch_*.pt"))
                    for old_file in old_best_files:
                        try:
                            os.remove(old_file)
                            logger.info(f"🗑️  删除旧的最佳权重: {os.path.basename(old_file)}")
                        except Exception as e:
                            logger.warning(f"⚠️ 删除旧权重失败: {e}")
                    
                    # 保存新的最佳权重，文件名包含epoch编号
                    self.save_checkpoint(epoch, best_save_dir, filename=f'cfca_epoch_{epoch+1}.pt', best_loss=best_loss)
                    
            else:
                logger.warning(f"⚠️ 警告：本 Epoch {epoch+1} 无有效样本训练，请检查数据集")
            
            # 定期保存检查点 (每1轮保存，不覆盖，保留历史)
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(epoch, save_dir, filename=None, best_loss=best_loss)  # None会使用默认的epoch命名
        
        logger.info("🎉 训练完成！")
    
    def save_checkpoint(self, epoch: int, save_dir: str, filename: str = None, best_loss: float = None):
        """保存检查点 - 只保存可训练的参数"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 只保存 cfca 相关的参数（包括 buffer）
        cfca_state = {}
        
        # 1. 保存可训练参数 (Weights & Bias)
        for name, param in self.transformer.named_parameters():
            if param.requires_grad:
                cfca_state[name] = param.data.cpu()
        
        # 2. 保存相关的 Buffers (Running Mean/Var for BN)
        for name, buffer in self.transformer.named_buffers():
            if "cfca_" in name:
                cfca_state[name] = buffer.data.cpu()
        
        checkpoint = {
            'epoch': epoch,
            'cfca_state_dict': cfca_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'config': self.config,
            'best_loss': best_loss  # 🔧 保存best_loss用于恢复训练
        }
        
        if filename is None:
            filename = f'cfca_epoch_{epoch+1}.pt'  # epoch+1 因为epoch从0开始
            
        save_path = os.path.join(save_dir, filename)
        torch.save(checkpoint, save_path)
        logger.info(f"💾 检查点已保存: {save_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """从检查点恢复训练"""
        logger.info(f"🔄 正在加载检查点: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")
            
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载 cfca 参数
        missing_keys = []
        transformer_state_dict = self.transformer.state_dict()
        
        for name, param_data in checkpoint['cfca_state_dict'].items():
            if name in transformer_state_dict:
                transformer_state_dict[name].copy_(param_data.to(self.device))
                logger.debug(f"✅ 已加载参数: {name}")
            else:
                missing_keys.append(name)
                
        if missing_keys:
            logger.warning(f"⚠️ 缺少以下参数: {missing_keys}")
            
        # 加载优化器和调度器状态
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        epoch = checkpoint['epoch']
        best_loss = checkpoint.get('best_loss', float('inf'))
        logger.info(f"✅ 检查点加载完成，已完成第{epoch+1}轮，将从第{epoch+2}轮继续训练")
        logger.info(f"   - 当前最佳损失: {best_loss:.6f}")
        return epoch + 1, best_loss

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="cfca Training Script - 时序自回归模块训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 从头开始训练（启用 cfca）
  python train_cfca.py --enable_cfca
  
  # 从检查点恢复训练
  python train_cfca.py --enable_cfca --resume_from_checkpoint checkpoints/cfca/cfca_checkpoint_epoch_10.pt
  
  # 完整参数示例
  python train_cfca.py --enable_cfca --chunk_size 3 --ar_scale 0.2 --batch_size 1 --num_epochs 30
        """
    )
    
    # 🔧 恢复训练配置
    parser.add_argument(
        '--resume_from_checkpoint', 
        type=str, 
        default=None,
        help='指定检查点文件路径来恢复训练'
    )
    
    # 基础训练参数
    parser.add_argument('--batch_size', type=int, default=1, help='批次大小 (默认: 1)')
    parser.add_argument('--num_epochs', type=int, default=50, help='训练轮数 (默认: 50，小数据集需要更多epoch)')
    parser.add_argument('--cfca_lr', type=float, default=5e-5, help='cfca 学习率 (默认: 5e-5，降低以防止梯度爆炸)')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='梯度累积步数 (默认: 4)')
    
    # 🔧 cfca 模块参数
    parser.add_argument(
        '--enable_cfca', 
        action='store_true',
        help='是否启用 cfca 模块 (默认: False)'
    )
    # 🔧 cfca 超参数（针对17帧、139样本优化）
    parser.add_argument('--chunk_size', type=int, default=4, help='cfca chunk 大小 (默认: 4，17帧→VAE后5帧，去第1帧剩4帧正好1个chunk)')
    parser.add_argument('--ar_scale', type=float, default=0.1, help='cfca 残差系数 (默认: 0.1，降低以提高稳定性)')
    parser.add_argument('--cfca_num_heads', type=int, default=8, help='AutoRegressiveTransformer 头数 (默认: 8)')
    parser.add_argument('--cfca_ff_dim', type=int, default=1024, help='AutoRegressiveTransformer FF维度 (默认: 1024，降低以防止过拟合)')
    parser.add_argument('--cfca_num_layers', type=int, default=4, help='AutoRegressiveTransformer 层数 (默认: 4，降低以防止过拟合)')
    parser.add_argument('--cfca_patch_h', type=int, default=4, help='ARCrossAttention patch 高度 (默认: 4)')
    parser.add_argument('--cfca_patch_w', type=int, default=6, help='ARCrossAttention patch 宽度 (默认: 6)')
    
    return parser.parse_args()

def main():
    """主训练流程"""
    # 🔧 解析命令行参数
    args = parse_args()
    
    # 🔍 显示解析的参数
    logger.info("=" * 60)
    logger.info("🔍 命令行参数解析结果:")
    logger.info(f"   --resume_from_checkpoint: {args.resume_from_checkpoint}")
    logger.info(f"   --batch_size: {args.batch_size}")
    logger.info(f"   --num_epochs: {args.num_epochs}")
    logger.info(f"   --gradient_accumulation_steps: {args.gradient_accumulation_steps}")
    logger.info(f"   --enable_cfca: {args.enable_cfca}")
    logger.info(f"   --chunk_size: {args.chunk_size}")
    logger.info(f"   --ar_scale: {args.ar_scale}")
    logger.info("=" * 60)
    
    config = {
        # 模型配置
        'model_path': 'ckpts',
        'cfca_lr': args.cfca_lr,
        'gradient_accumulation_steps': args.gradient_accumulation_steps,
        'weight_decay': 1e-3,        # 🔧 强正则化（139样本，需要强约束防止过拟合）
        'T_0': 1000,
        'batch_size': args.batch_size,
        'num_epochs': args.num_epochs,
        'save_every': 2,             # 🔧 每2轮保存一次（小数据集，降低保存频率）
        'save_dir': './checkpoints/cfca',
        
        # 🔧 视频数据配置
        'data_dir': 'data/DiffAttention',
        'max_num_frames': 17, # 🔑 原始视频帧数（13帧 -> VAE编码后4帧，17-5，9-3）
        'num_workers': 0,
        'debug_mode': True,
        'noised_image_dropout': 0.05,
        
        # 🔧 cfca 控制
        'enable_cfca': args.enable_cfca,
        'cfca_chunk_size': args.chunk_size,
        'cfca_ar_scale': args.ar_scale,
        'cfca_num_heads': args.cfca_num_heads,
        'cfca_ff_dim': args.cfca_ff_dim,
        'cfca_num_layers': args.cfca_num_layers,
        'cfca_patch_h': args.cfca_patch_h,
        'cfca_patch_w': args.cfca_patch_w,
        
        # 恢复训练配置
        'resume_from_checkpoint': args.resume_from_checkpoint,
    }
    
    # 🔧 设置日志级别
    if config.get('debug_mode', False):
        logger.setLevel(logging.DEBUG)
        logging.getLogger('video_data_loader').setLevel(logging.DEBUG)
        logger.info("🔧 启用全局 DEBUG 模式")
    
    # 创建训练器
    trainer = cfcaTrainer(config)
    
    # 🔄 检查是否从检查点恢复训练
    start_epoch = 0
    best_loss = float('inf')
    
    if config.get('resume_from_checkpoint'):
        checkpoint_path = config['resume_from_checkpoint']
        logger.info(f"🔄 检测到检查点参数: {checkpoint_path}")
        
        if os.path.exists(checkpoint_path):
            logger.info(f"✅ 检查点文件存在，开始加载...")
            start_epoch, best_loss = trainer.load_checkpoint(checkpoint_path)
            logger.info(f"🎯 恢复成功！将从第 {start_epoch + 1} 轮开始继续训练")
        else:
            logger.error(f"❌ 检查点文件不存在: {checkpoint_path}")
            return
    else:
        logger.info("📝 未指定检查点参数，从头开始训练...")
    
    config['start_epoch'] = start_epoch
    config['best_loss'] = best_loss
    
    logger.info("=" * 60)
    logger.info("🎯 cfca 模块训练开始！")
    logger.info("=" * 60)
    logger.info("📝 训练配置:")
    logger.info(f"   ✅ enable_cfca: {config['enable_cfca']}")
    logger.info(f"   - Chunk Size: {config['cfca_chunk_size']}")
    logger.info(f"   - AR Scale: {config['cfca_ar_scale']}")
    logger.info(f"   - Learning Rate: {config['cfca_lr']}")
    logger.info(f"   - Batch Size: {config['batch_size']}")
    logger.info(f"   - Epochs: {config['num_epochs']}")
    logger.info(f"   - Gradient Accumulation: {config['gradient_accumulation_steps']}")
    logger.info(f"   - Save Dir: {config['save_dir']}")
    logger.info(f"   - Data Dir: {config['data_dir']}")
    logger.info("=" * 60)
    
    # 🔧 检查数据目录是否存在
    if not os.path.exists(config['data_dir']):
        logger.error(f"❌ 数据目录不存在: {config['data_dir']}")
        raise FileNotFoundError(f"数据目录不存在: {config['data_dir']}")
    
    try:
        # 🔧 创建视频数据加载器
        logger.info("🔧 创建视频数据加载器...")
        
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
        
        # 🔧 重新设置 Scheduler
        try:
            from transformers import get_cosine_schedule_with_warmup
            
            accum_steps = config.get('gradient_accumulation_steps', 1)
            num_batches_per_epoch = len(train_dataloader)
            num_updates_per_epoch = (num_batches_per_epoch + accum_steps - 1) // accum_steps
            num_training_steps = config['num_epochs'] * num_updates_per_epoch
            # 🔧 增加 warmup 比例到 15%（cfca 是新模块，需要更长 warmup）
            num_warmup_steps = int(num_training_steps * 0.15)
            
            if start_epoch == 0:
                trainer.lr_scheduler = get_cosine_schedule_with_warmup(
                    trainer.optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=num_training_steps
                )
                logger.info(f"✅ LR Scheduler 已创建（从头训练）")
                logger.info(f"   - Warmup步数: {num_warmup_steps} (15%)")
                logger.info(f"   - 总训练步数: {num_training_steps}")
            else:
                already_trained_steps = start_epoch * num_updates_per_epoch
                new_scheduler = get_cosine_schedule_with_warmup(
                    trainer.optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=num_training_steps
                )
                new_scheduler.last_epoch = already_trained_steps
                trainer.lr_scheduler = new_scheduler
                logger.info(f"✅ LR Scheduler 已更新（恢复训练）")
        except ImportError:
            logger.warning("⚠️ transformers 库未安装，使用默认 scheduler")
        
        # 开始训练
        trainer.train(train_dataloader)
        
    except Exception as e:
        logger.error(f"❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()
