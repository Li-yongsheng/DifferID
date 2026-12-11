
import glob
import json
import math
import os
from typing import Any, List, Dict, Optional, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.attention_processor import AttentionProcessor, CogVideoXAttnProcessor2_0
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import CogVideoXPatchEmbed, TimestepEmbedding, Timesteps
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import AdaLayerNorm, CogVideoXLayerNormZero
from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers
from diffusers.utils.torch_utils import maybe_allow_in_graph


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# =========================== cfca 组件 ===========================

class RoPE(nn.Module):
    """
    旋转位置编码 (Rotary Positional Embeddings)
    用于为自回归 Transformer 提供位置信息
    """
    def __init__(self, dim, max_len=5000):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self._inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))

    def forward(self, x):
        """
        Args:
            x: [B, F, C, HW] - 4D tensor
        Returns:
            x + pos_emb: [B, F, C, HW]
        """
        seq_len = x.size(1)
        inv_freq = self._inv_freq.to(x.device)
        
        # 动态计算频率
        freqs = torch.einsum('i,j->ij', torch.arange(seq_len, device=x.device), inv_freq)
        freqs = freqs.unsqueeze(0)  # [1, seq_len, dim//2]
        
        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        pos_emb = torch.stack([sin, cos], dim=-1)  # [1, seq_len, dim//2, 2]
        
        B, F, C, HW = x.shape
        pos_emb = pos_emb.view(1, seq_len, -1)  # [1, seq_len, dim]
        pos_emb = pos_emb.unsqueeze(2)  # [1, seq_len, 1, dim]
        pos_emb = pos_emb.expand(B, F, C, HW)  # [B, F, C, HW]
        
        return x + pos_emb.to(x.device)


class SelfAttention(nn.Module):
    """多头自注意力机制
    
     注意：这个注意力机制在**通道维度 C**上做注意力，不是空间维度 HW
    """
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
    
    def forward(self, x, msk=None):
        """
        Args:
            x: [B, F, C, HW] - 其中 HW = H * W (空间维度展平)
        Returns:
            out: [B, F, C, HW]
            
        注意：
        - Linear 层作用在最后一个维度 HW 上
        - 但 reshape 后，注意力实际上在通道维度 C 上计算
        """
        B, F, C, HW = x.shape
        
        # Linear 层作用在 HW 维度上
        q = self.query(x)  # [B, F, C, HW]
        k = self.key(x)    # [B, F, C, HW]
        v = self.value(x)  # [B, F, C, HW]
        
        # 🔧 关键：Reshape 将 C 维度分成多头，注意力在 C 上计算
        # 这和标准的多头注意力不同（标准做法是在特征维度上分头）
        q = q.view(B, F, self.num_heads, C // self.num_heads, HW)  # [B, F, heads, C//heads, HW]
        k = k.view(B, F, self.num_heads, C // self.num_heads, HW)
        v = v.view(B, F, self.num_heads, C // self.num_heads, HW)
        
        # 计算注意力分数：(C//heads) x (C//heads)
        # ⚠️ 这里是通道间的注意力，不是空间注意力！
        attn_score = torch.matmul(q, k.transpose(-2, -1))  # [B, F, heads, C//heads, C//heads]
        
        
        attn_prob = torch.softmax(attn_score, dim=-1)  # [B, F, heads, C//heads, C//heads]
        
        # out: [B, F, heads, C//heads, HW]
        out = torch.matmul(attn_prob, v)
        
        # 还原形状
        out = out.transpose(2, 3).contiguous().view(B, F, C, HW)  # [B, F, C, HW]
        
        return self.out_proj(out)


class SimpleFeedForward(nn.Module):
    """
    简单的前馈网络
    用于 Trans 内部
    """
    def __init__(self, dim, ff_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, dim)
        self.dropout = nn.Dropout(0.2)  # 🔧 增加 dropout 到 0.2 防止过拟合
    
    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Trans(nn.Module):
    """
    Args:
        hidden_dim: 特征维度 (C * HW)
        num_heads: 多头注意力头数
        ff_dim: 前馈网络维度
        num_layers: Transformer 层数
        max_len: 最大序列长度
    """
    def __init__(self, hidden_dim, num_heads, ff_dim, num_layers, max_len=5000):
        super().__init__()
        self.positional_encoding = RoPE(hidden_dim, max_len)
        
        # 多层注意力和前馈网络
        self.attn_layers = nn.ModuleList([
            SelfAttention(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.ff_layers = nn.ModuleList([
            SimpleFeedForward(hidden_dim, ff_dim) for _ in range(num_layers)
        ])
    
    def forward(self, x, causal_msk=None):
        B, F, C, HW = x.shape
        
        # 添加位置编码
        x = self.positional_encoding(x).to(torch.bfloat16)
        
        # 多层 Transformer
        for i in range(len(self.attn_layers)):
            x = self.attn_layers[i](x, causal_msk) + x  # 残差连接
            x = self.ff_layers[i](x) + x  # 残差连接
        
        return x


class CrossAtt(nn.Module):
    """
    Args:
        dim: 输出特征维度 (C * patch_h * patch_w)
        dim_head: 单头维度
        heads: 多头数量
        kv_dim: Key/Value 的特征维度
        patch_h: Patch 高度
        patch_w: Patch 宽度
    """
    def __init__(self, *, dim=3072, dim_head=128, heads=16, kv_dim=4096, patch_h=4, patch_w=6):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        self.scale = (dim_head ** -0.5)
        inner_dim = dim_head * heads
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(kv_dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Q, K, V 投影
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(kv_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        
        self.patch_h = patch_h
        self.patch_w = patch_w
    
    def forward(self, x: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, F, C, H, W] (Key/Value)
            latents: [B, F, C, H, W] (Query)
        Returns:
            out: [B, F, C, H, W]
        """
        # 1. Patchify: [B, F, C, H, W] -> [B, F, NP, patch_dim]
        x_patch = self._patchify_spatial(x, self.patch_h, self.patch_w)
        latents_patch = self._patchify_spatial(latents, self.patch_h, self.patch_w)
        
        B, Frame, NP, patch_dim = x_patch.shape
        x_seq = x_patch.view(B, Frame * NP, patch_dim)
        lat_seq = latents_patch.view(B, Frame * NP, patch_dim)
        
        # 2. Norm + Q/KV
        x_seq = self.norm1(x_seq)
        lat_seq = self.norm2(lat_seq)
        
        q = self.to_q(lat_seq)
        kv = self.to_kv(x_seq)
        k, v = kv.chunk(2, dim=-1)
        
        # Reshape for multi-head attention
        q = self._reshape_tensor(q, self.heads)
        k = self._reshape_tensor(k, self.heads)
        v = self._reshape_tensor(v, self.heads)
        
        # 3. Attention
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        attn = (q * scale) @ (k * scale).transpose(-2, -1)
        attn = F.softmax(attn.float(), dim=-1).to(attn.dtype)
        out = attn @ v
        
        # 4. Concat heads and project
        out = out.permute(0, 2, 1, 3).reshape(B, Frame * NP, -1)
        out = self.to_out(out)
        
        # 5. Unpatchify: [B, Frame*NP, dim] -> [B, F, C, H, W]
        out_patch = out.view(B, Frame, NP, patch_dim)
        out_5d = self._unpatchify_spatial(out_patch, x.shape[2], x.shape[3], x.shape[4], self.patch_h, self.patch_w)
        
        return out_5d
    
    def _patchify_spatial(self, tensor, patch_h, patch_w):
        """[B, F, C, H, W] -> [B, F, NP, C*patch_h*patch_w]"""
        B, F, C, H, W = tensor.shape
        assert H % patch_h == 0 and W % patch_w == 0, f"H={H}, W={W} must be divisible by patch_h={patch_h}, patch_w={patch_w}"
        
        nh = H // patch_h
        nw = W // patch_w
        tensor = tensor.view(B, F, C, nh, patch_h, nw, patch_w)
        tensor = tensor.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        tensor = tensor.view(B, F, nh * nw, C * patch_h * patch_w)
        return tensor
    
    def _unpatchify_spatial(self, x_patch, C, H, W, patch_h, patch_w):
        """[B, F, NP, C*patch_h*patch_w] -> [B, F, C, H, W]"""
        B, F, NP, patch_dim = x_patch.shape
        nh = H // patch_h
        nw = W // patch_w
        assert NP == nh * nw, f"NP={NP} must equal nh*nw={nh*nw}"
        
        x_patch = x_patch.view(B, F, nh, nw, C, patch_h, patch_w)
        x_patch = x_patch.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
        out = x_patch.view(B, F, C, H, W)
        return out
    
    def _reshape_tensor(self, tensor: torch.Tensor, heads: int):
        """[B, N, dim_head*heads] -> [B, heads, N, dim_head]"""
        b, n, dim = tensor.shape
        dim_head = dim // heads
        tensor = tensor.reshape(b, n, heads, dim_head)
        tensor = tensor.permute(0, 2, 1, 3)
        return tensor


class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm2D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class ConvLayer2D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, 
                 norm=nn.BatchNorm2d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer2D, self).__init__()
        self.conv = nn.Conv2d(
            in_dim, out_dim, kernel_size=kernel_size, stride=stride, padding=padding,
            dilation=dilation, groups=groups, bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm and hasattr(self.norm, 'weight'):
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1,
                 norm=nn.BatchNorm1d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(
            in_dim, out_dim, kernel_size=kernel_size, stride=stride, padding=padding,
            dilation=dilation, groups=groups, bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm and hasattr(self.norm, 'weight'):
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(dim, in_dim, 1, act_layer=None, bn_weight_init=0)
        
    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x



class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, L)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, L)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, L)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class ConvLayer2D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm2d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer2D, self).__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm1d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None
        
        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(dim, in_dim, 1, act_layer=None, bn_weight_init=0)
        
    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x



class RMSNormDiffAttn(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.dim = dim
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output


class Differ(nn.Module):
    """
    【核心原理】：
    给定输入 X，计算：
    1. Q, K, V 的线性投影
    2. 将 Q 和 K 分成两部分：Q₁/Q₂ 和 K₁/K₂
    3. 计算两个注意力图：A₁ = softmax(Q₁K₁ᵀ), A₂ = softmax(Q₂K₂ᵀ)
    4. 计算可学习的 λ：λ = exp(λ_q1·λ_k1) - exp(λ_q2·λ_k2) + λ_init
    5. 差分注意力：Output = (A₁ - λ·A₂)·V
    6. Headwise RMSNorm + 输出投影
    
    【为什么适合与 attn1 并联？】
    - attn1: 标准交叉注意力，负责全局语义建模（文本↔视频）
    - Differ: 差分注意力，负责去噪和特征锐化
    - 门控融合：让模型自适应地平衡两者的贡献
    
    【与原始 Transformer Attention 的区别】：
    1. 原始：单个注意力图 A = softmax(QKᵀ)
    2. Differ：差分 A_diff = A₁ - λ·A₂（类似"信号 - 噪声"）
    """
    def __init__(
        self, 
        dim: int,                      # 特征维度（如 1920）
        num_heads: int = 8,            # 注意力头数（必须是偶数）
        qkv_bias: bool = True,         # Q/K/V 投影是否使用 bias
        attn_drop: float = 0.,         # Attention dropout
        proj_drop: float = 0.,         # 输出投影 dropout
        lambda_init: float = 0.8,      # λ 的初始化常数
        slice_size: int = None         # 🔧 注意力分块大小（None=不分块，推荐512-1024）
    ):
        super().__init__()
        
        # ==================== 参数验证 ====================
        if num_heads % 2 != 0:
            raise ValueError(f"Differ 要求 num_heads 必须是偶数，当前为 {num_heads}")
        
        self.dim = dim
        self.num_heads = num_heads                 # 原始头数（如 30）
        self.effective_heads = num_heads // 2      # 有效头数（如 15）
        self.head_dim = dim // num_heads           # 每个头的维度（如 64）
        self.scaling = self.head_dim ** -0.5       # 缩放因子：1/sqrt(head_dim)
        self.slice_size = slice_size               # 🔧 分块大小（显存优化）
        
        # ==================== Q/K/V 投影层 ====================
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        
        # ==================== Dropout ====================
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        
        # ==================== Headwise RMSNorm ====================
        # 对每个头的输出（维度为 2*head_dim）进行归一化
        self.diff_norm = RMSNormDiffAttn(2 * self.head_dim, eps=1e-5, elementwise_affine=True)
        
        # ==================== 可学习的 λ 参数 ====================
        # λ = exp(λ_q1·λ_k1) - exp(λ_q2·λ_k2) + λ_init
        # 这些参数在训练中学习如何平衡两个注意力图的差分强度
        self.lambda_q1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1))
        self.lambda_init = lambda_init

    def _sliced_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                          B: int, N: int) -> torch.Tensor:
        """
        分块注意力计算（显存优化版本）
        
        将序列分成多个块，逐块计算注意力，避免产生完整的 [N, N] 注意力矩阵
        
        Args:
            q: Query [B, 2*effective_heads, N, head_dim]
            k: Key [B, 2*effective_heads, N, head_dim]
            v: Value [B, effective_heads, N, 2*head_dim]
            B: batch size
            N: 序列长度
        
        Returns:
            注意力输出 [B, effective_heads, N, 2*head_dim]
        """
        # 计算 lambda（只需计算一次）
        lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
        lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        
        # 初始化输出张量
        attn_output = torch.zeros(
            B, self.effective_heads, N, 2 * self.head_dim,
            device=q.device, dtype=q.dtype
        )
        
        # 分块处理
        for i in range(0, N, self.slice_size):
            end = min(i + self.slice_size, N)
            q_slice = q[:, :, i:end, :]  # [B, 2*effective_heads, slice, head_dim]
            
            # 计算当前块的注意力分数（与所有 key 计算）
            attn_scores_slice = torch.matmul(q_slice, k.transpose(-1, -2))  # [B, 2*effective_heads, slice, N]
            
            # Softmax + Dropout
            attn_probs_slice = F.softmax(attn_scores_slice, dim=-1)
            del attn_scores_slice  # 🔧 立即释放
            attn_probs_slice = self.attn_drop(attn_probs_slice)
            
            # 分离两个注意力图
            attn_probs_slice = attn_probs_slice.view(B, self.effective_heads, 2, end - i, N)
            
            # 差分注意力
            diff_attn_slice = attn_probs_slice[:, :, 0, :, :] - lambda_full * attn_probs_slice[:, :, 1, :, :]
            del attn_probs_slice  # 🔧 立即释放
            
            # 应用到 V
            attn_output[:, :, i:end, :] = torch.matmul(diff_attn_slice, v)
            del diff_attn_slice  # 🔧 立即释放
        
        return attn_output
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [B, N, dim]
                - B: batch size
                - N: 序列长度（文本 + 视频 token 数）
                - dim: 特征维度（如 1920）
        
        Returns:
            输出张量 [B, N, dim]
        """
        B, N, _ = x.shape
        
        # ==================== 1. Q/K/V 投影 ====================
        q = self.q_proj(x)  # [B, N, dim]
        k = self.k_proj(x)  # [B, N, dim]
        v = self.v_proj(x)  # [B, N, dim]
        
        # ==================== 2. Reshape 并分割 ====================
        # Q/K reshape 成 [B, N, 2*effective_heads, head_dim] 然后分成两半，如[B, N, 1920] → [B, N, 30, 64]
        # 
        q = q.view(B, N, 2 * self.effective_heads, self.head_dim)
        k = k.view(B, N, 2 * self.effective_heads, self.head_dim)
        # V reshape 成 [B, N, effective_heads, 2*head_dim]（通道数翻倍）
        v = v.view(B, N, self.effective_heads, 2 * self.head_dim)
        
        # Transpose: 将头维度移到前面
        # q, k: [B, 2*effective_heads, N, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        # v: [B, effective_heads, N, 2*head_dim]
        v = v.transpose(1, 2)
        
        # ==================== 3. 缩放 Q ，防止注意力分数点积过大，导致 softmax 函数饱和，梯度消失====================
        q = q * self.scaling
        
        # ==================== 4-9. 计算注意力（支持分块优化）====================
        # 🔧 如果启用了 slice_size，使用分块计算节省显存
        if self.slice_size is not None and N > self.slice_size:
            # 分块计算注意力，逐块处理以降低峰值显存
            attn_output = self._sliced_attention(q, k, v, B, N)
        else:
            # 原始逻辑：一次性计算（向后兼容）
            # ==================== 4. 计算注意力分数 ====================
            # [B, 2*effective_heads, N, head_dim] @ [B, 2*effective_heads, head_dim, N]
            # -> [B, 2*effective_heads, N, N]
            attn_scores = torch.matmul(q, k.transpose(-1, -2))
            
            # ==================== 5. Softmax + Dropout ====================
            attn_probs = F.softmax(attn_scores, dim=-1)
            del attn_scores  # 🔧 立即释放显存
            attn_probs = self.attn_drop(attn_probs)
            
            # ==================== 6. 分离两个注意力图 ====================
            # [B, 2*effective_heads, N, N] -> [B, effective_heads, 2, N, N]
            attn_probs = attn_probs.view(B, self.effective_heads, 2, N, N)
            
            # ==================== 7. 计算 λ ====================
            lambda_1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
            lambda_2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
            lambda_full = lambda_1 - lambda_2 + self.lambda_init
            
            # ==================== 8. 差分注意力 ====================
            diff_attn = attn_probs[:, :, 0, :, :] - lambda_full * attn_probs[:, :, 1, :, :]
            del attn_probs  # 🔧 立即释放显存
            
            # ==================== 9. 应用到 V ====================
            attn_output = torch.matmul(diff_attn, v)
            del diff_attn  # 🔧 立即释放显存
        
        # ==================== 10. Headwise RMSNorm ====================
        # 对每个头的输出进行归一化，并乘以 (1 - λ_init) 缩放
        attn_output = self.diff_norm(attn_output) * (1 - self.lambda_init)
        
        # ==================== 11. 拼接多头 ====================
        # [B, effective_heads, N, 2*head_dim] -> [B, N, effective_heads, 2*head_dim]
        # -> [B, N, dim]
        attn_output = attn_output.transpose(1, 2).reshape(B, N, self.dim)
        
        # ==================== 12. 输出投影 + Dropout ====================
        x_out = self.out_proj(attn_output)
        del attn_output  # 🔧 立即释放显存
        x_out = self.proj_drop(x_out)
        
        # 🔧 清理 Q/K/V 张量（在最后清理，确保不影响计算）
        del q, k, v
        
        return x_out


class PerceiverAttention(nn.Module):
    """
    PerceiverAttention - Perceiver 架构的核心注意力模块
    
    【设计思想】：
    这是 Perceiver 架构的核心组件，实现了交叉注意力机制。
    Perceiver 架构的核心思想是使用少量可学习的查询（latents）来"询问"大量的输入特征（image_embeds），
    从而将高维输入压缩到低维的查询空间中。
    
    【在 ConsisID 中的作用】：
    在 LocalFacialExtractor 中，PerceiverAttention 用于：
    1. 让32个可学习查询向量"询问"身份token和视觉特征
    2. 从身份向量（InsightFace）和视觉特征（EVA-CLIP）中提取有用的信息
    3. 融合身份信息和视觉信息，生成用于身份保持的面部特征
    
    【关键设计】：
    - Query 来自 latents（可学习查询 + 身份token）
    - Key/Value 来自 [image_embeds, latents] 的拼接
    - 这样设计使得查询之间可以相互关注，同时也可以关注视觉特征和身份信息
    """
    def __init__(self, dim: int, dim_head: int = 64, heads: int = 8, kv_dim: Optional[int] = None):
        """
        初始化 PerceiverAttention 模块
        
        Args:
            dim: 特征维度（默认 1024）
            dim_head: 每个注意力头的维度（默认 64）
            heads: 注意力头的数量（默认 8，在 LFE 中使用 16）
            kv_dim: Key/Value 的维度（可选，如果与 dim 不同则使用此值）
        """
        super().__init__()

        # ==================== 注意力缩放因子 ====================
        # 【数学原理】：
        # 在缩放点积注意力中，需要将注意力分数除以 sqrt(d_k) 来防止梯度消失
        # 这里使用 dim_head**-0.5 = 1/sqrt(dim_head) 作为缩放因子
        # 例如：dim_head=64 时，scale = 1/sqrt(64) = 0.125
        #
        # 【为什么需要缩放？】
        # 当 dim_head 较大时，Q @ K^T 的点积值会很大，导致 softmax 后的分布过于尖锐
        # 缩放后可以让注意力分布更平滑，有利于梯度传播和模型学习
        self.scale = dim_head**-0.5
        
        # ==================== 注意力头相关参数 ====================
        self.dim_head = dim_head  # 每个注意力头的维度（64）
        self.heads = heads        # 注意力头的数量（8 或 16）
        
        # ==================== 内部维度计算 ====================
        # inner_dim 是经过多头注意力后的总维度
        # 例如：dim_head=64, heads=16 时，inner_dim = 64 * 16 = 1024
        # 这意味着所有注意力头的输出拼接后，总维度等于输入维度
        inner_dim = dim_head * heads

        # ==================== 归一化层 ====================
        # 【LayerNorm 的作用】：
        # 1. 稳定训练：归一化可以防止激活值过大或过小
        # 2. 加速收敛：归一化后的数据分布更稳定，有利于梯度下降
        # 3. 减少内部协变量偏移：减少训练过程中数据分布的变化
        #
        # 【两个归一化层】：
        # - norm1: 用于归一化 image_embeds（Key/Value 侧的输入）
        #   * 如果 kv_dim 不为 None，则使用 kv_dim 作为归一化维度
        #   * 否则使用 dim 作为归一化维度
        # - norm2: 用于归一化 latents（Query 侧的输入）
        #   * 始终使用 dim 作为归一化维度
        #
        # 【为什么需要两个归一化层？】
        # image_embeds 和 latents 可能来自不同的特征空间，需要分别归一化
        self.norm1 = nn.LayerNorm(dim if kv_dim is None else kv_dim)
        self.norm2 = nn.LayerNorm(dim)

        # ==================== 线性投影层 ====================
        # 【to_q: Query 投影层】
        # 将 latents 投影到 Query 空间
        # 输入维度：dim (1024)
        # 输出维度：inner_dim (dim_head * heads = 64 * 16 = 1024)
        # 无偏置项（bias=False），这是 Transformer 的标准做法
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        
        # 【to_kv: Key/Value 投影层】
        # 将拼接后的 [image_embeds, latents] 投影到 Key 和 Value 空间
        # 输入维度：dim 或 kv_dim（如果提供）
        # 输出维度：inner_dim * 2（因为要同时生成 Key 和 Value）
        # 例如：inner_dim=1024 时，输出 2048 维，然后通过 chunk(2) 分成 Key 和 Value
        # 无偏置项（bias=False）
        self.to_kv = nn.Linear(dim if kv_dim is None else kv_dim, inner_dim * 2, bias=False)
        
        # 【to_out: 输出投影层】
        # 将多头注意力的输出投影回原始维度
        # 输入维度：inner_dim (1024)
        # 输出维度：dim (1024)
        # 无偏置项（bias=False）
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, image_embeds: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """
        前向传播：执行 Perceiver 交叉注意力计算
        
        Args:
            image_embeds: 图像嵌入特征（即 ctx_feature）
                - 形状：[batch, 5+seq_len, 1024]
                - 包含：5个身份token + 视觉特征
            latents: 可学习查询（latents）
                - 形状：[batch, 37, 1024]
                - 包含：32个可学习查询 + 5个身份token
        
        Returns:
            output: 更新后的 latents
                - 形状：[batch, 37, 1024]
                - 已经融合了身份信息和视觉信息
        """
        # ==================== 步骤1：归一化 ====================
        # 【作用】：
        # 对输入进行归一化，稳定训练过程
        # - image_embeds: 归一化 Key/Value 侧的输入
        # - latents: 归一化 Query 侧的输入
        #
        # 【LayerNorm 的计算】：
        # 对每个样本的每个特征维度进行归一化：
        # normalized = (x - mean(x)) / sqrt(var(x) + eps)
        # 这样可以确保每个特征维度的均值为0，方差为1
        image_embeds = self.norm1(image_embeds)
        latents = self.norm2(latents)

        # ==================== 获取批次和序列长度 ====================
        # 从 latents 的形状中提取批次大小和序列长度
        # latents 形状：[batch, 37, 1024]
        # - batch_size: 批次大小
        # - seq_len: 序列长度（37，包含32个查询 + 5个身份token）
        batch_size, seq_len, _ = latents.shape

        # ==================== 生成 Q、K、V ====================
        # 【关键：身份token在Query和Key/Value中都出现！】
        #
        # Query: 来自 latents [batch, 37, 1024]
        #   - 包含 32 个可学习查询 + 5 个身份token
        #   - 顺序：[查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
        #   - 身份token告诉查询"要找什么身份"
        query = self.to_q(latents)
        
        # ==================== Key/Value的构建（关键步骤）====================
        # 【重要理解：为什么Key/Value侧包含32个查询向量？】
        #
        # Key/Value: 来自 [image_embeds, latents] 的拼接
        #   - image_embeds (即ctx_feature): [batch, 5+seq_len, 1024]
        #     * 包含 5 个身份token + 视觉特征
        #     * 顺序：[身份token₁, ..., 身份token₅, 视觉特征₁, ..., 视觉特征ₙ]
        #     * 注意：ctx_feature本身不包含32个查询向量！
        #
        #   - latents: [batch, 37, 1024]
        #     * 包含 32 个查询 + 5 个身份token
        #     * 顺序：[查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
        #
        #   - kv_input: [batch, 5+seq_len+37, 1024]
        #     * 通过拼接 [ctx_feature, latents] 得到
        #     * 顺序：[身份token₁, ..., 身份token₅, 视觉特征₁, ..., 视觉特征ₙ,
        #             查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]

        kv_input = torch.cat((image_embeds, latents), dim=-2)
        key, value = self.to_kv(kv_input).chunk(2, dim=-1)

        # ==================== 步骤3：重塑为多头注意力格式 ====================
        # 【多头注意力的原理】：
        # 将 Q、K、V 分成多个"头"（heads），每个头独立计算注意力
        # 这样可以并行处理多个不同的注意力模式，提高模型的表达能力
        #
        # 【重塑过程】：
        # 原始形状：
        #   query: [batch, seq_len, inner_dim] = [batch, 37, 1024]
        #   key:   [batch, kv_len, inner_dim] = [batch, 5+seq_len+37, 1024]
        #   value: [batch, kv_len, inner_dim] = [batch, 5+seq_len+37, 1024]
        #
        # 重塑后形状：
        #   query: [batch, heads, seq_len, dim_head] = [batch, 16, 37, 64]
        #   key:   [batch, heads, kv_len, dim_head] = [batch, 16, 5+seq_len+37, 64]
        #   value: [batch, heads, kv_len, dim_head] = [batch, 16, 5+seq_len+37, 64]
        #
        # 【reshape 和 transpose 的作用】：
        # 1. reshape: 将最后一维（inner_dim）分成 heads 和 dim_head
        #    [batch, seq_len, inner_dim] -> [batch, seq_len, heads, dim_head]
        # 2. transpose(1, 2): 交换 heads 和 seq_len 维度
        #    [batch, seq_len, heads, dim_head] -> [batch, heads, seq_len, dim_head]
        #
        # 【为什么需要 transpose？】
        # 这样可以让每个头独立处理，便于并行计算
        query = query.reshape(query.size(0), -1, self.heads, self.dim_head).transpose(1, 2)
        key = key.reshape(key.size(0), -1, self.heads, self.dim_head).transpose(1, 2)
        value = value.reshape(value.size(0), -1, self.heads, self.dim_head).transpose(1, 2)

        # ==================== 步骤4：计算注意力权重 ====================
        # 【缩放点积注意力公式】：
        # Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
        #
        # 【缩放因子】：
        # 这里使用 scale = 1 / sqrt(sqrt(dim_head)) 而不是标准的 1 / sqrt(dim_head)
        # 这是为了在 float16 精度下更稳定（注释中提到 "More stable with f16"）
        # 例如：dim_head=64 时，scale = 1 / sqrt(sqrt(64)) = 1 / sqrt(8) ≈ 0.354
        #
        # 【计算过程】：
        # 1. query * scale: 缩放 Query [batch, heads, seq_len, dim_head]
        # 2. key * scale: 缩放 Key [batch, heads, kv_len, dim_head]
        # 3. key.transpose(-2, -1): 转置 Key [batch, heads, dim_head, kv_len]
        # 4. (query * scale) @ (key * scale).transpose(-2, -1):
        #    计算注意力分数 [batch, heads, seq_len, kv_len]
        #    - 每个元素表示 Query 中第 i 个位置对 Key 中第 j 个位置的注意力分数
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (query * scale) @ (key * scale).transpose(-2, -1)
        
        # ==================== 步骤5：Softmax 归一化 ====================
        # 【Softmax 的作用】：
        # 将注意力分数转换为概率分布，使得：
        # 1. 所有分数都在 [0, 1] 范围内
        # 2. 每一行的分数之和为 1（归一化）
        # 3. 较大的分数会被放大，较小的分数会被抑制
        #
        # 【计算过程】：
        # 1. weight.float(): 转换为 float32 精度（提高数值稳定性）
        # 2. torch.softmax(..., dim=-1): 在最后一个维度（kv_len）上进行 softmax
        #    - 对每一行（每个 Query 位置）的注意力分数进行归一化
        # 3. .type(weight.dtype): 转换回原始数据类型（保持精度一致性）
        #
        # 【注意力权重矩阵的含义】：
        # weight[i, j] 表示 Query 中第 i 个位置对 Key/Value 中第 j 个位置的注意力权重
        # 例如：weight[0, 5] 表示第1个查询对第6个视觉特征的注意力权重
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        
        # ==================== 步骤6：加权求和 ====================
        # 【加权求和公式】：
        # output = weight @ value
        #
        # 【计算过程】：
        # - weight: [batch, heads, seq_len, kv_len] - 注意力权重矩阵
        # - value:  [batch, heads, kv_len, dim_head] - Value 矩阵
        # - output: [batch, heads, seq_len, dim_head] - 加权后的输出
        #
        # 【数学含义】：
        # 对于每个 Query 位置，根据注意力权重对 Value 进行加权求和
        # output[i] = sum(weight[i, j] * value[j] for j in range(kv_len))
        # 这样每个 Query 位置都融合了所有 Key/Value 位置的信息
        output = weight @ value

        # ==================== 步骤7：重塑回原始格式 ====================
        # 【重塑过程】：
        # 1. permute(0, 2, 1, 3): 交换 heads 和 seq_len 维度
        #    [batch, heads, seq_len, dim_head] -> [batch, seq_len, heads, dim_head]
        # 2. reshape(batch_size, seq_len, -1): 将 heads 和 dim_head 合并
        #    [batch, seq_len, heads, dim_head] -> [batch, seq_len, inner_dim]
        #    其中 inner_dim = heads * dim_head
        #
        # 【最终形状】：
        # output: [batch, seq_len, inner_dim] = [batch, 37, 1024]
        output = output.permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)

        # ==================== 步骤8：输出投影 ====================
        # 【输出投影的作用】：
        # 1. 将多头注意力的输出投影回原始维度
        # 2. 融合不同注意力头的信息
        # 3. 提供额外的非线性变换能力（虽然这里是线性的，但配合残差连接可以实现非线性）
        #
        # 【最终输出】：
        # 返回更新后的 latents，形状 [batch, 37, 1024]
        # 这个输出会通过残差连接与原始 latents 相加（在调用处完成）
        return self.to_out(output)


class LocalFacialExtractor(nn.Module):
    """
    Local Facial Extractor (LFE) - 局部面部特征提取器
    
    这个模块的核心作用是：融合身份向量（Face ID）和视觉特征（EVA-CLIP），生成用于指导视频生成的面部特征。
    
    【设计思想】：
    1. 使用 Perceiver 架构：通过可学习的查询（queries）来"询问"输入特征
    2. 多尺度处理：处理来自 EVA-CLIP 不同层的视觉特征（5个尺度）
    3. 身份融合：将 InsightFace 的身份向量与视觉特征融合
    4. 特征增强：可选的面部特征增强模块，进一步提升特征质量
    
    【输入】：
    - id_embeds: [batch, id_dim] - 来自 InsightFace 的身份向量（Face ID）
    - vit_hidden_states: List[Tensor] - 来自 EVA-CLIP 的多层视觉特征（5个尺度）
    
    【输出】：
    - latents: [batch, num_queries, output_dim] - 融合后的面部特征
    """
    def __init__(
        self,
        id_dim: int = 1280,              # 身份向量的维度（来自 InsightFace）
        vit_dim: int = 1024,              # 视觉特征的维度（来自 EVA-CLIP）
        depth: int = 10,                  # 总层数（会被 num_scale 分割）
        dim_head: int = 64,               # 每个注意力头的维度
        heads: int = 16,                  # 注意力头的数量
        num_id_token: int = 5,            # 身份 token 的数量
        num_queries: int = 32,            # 可学习查询的数量
        output_dim: int = 2048,           # 输出特征的维度
        ff_mult: int = 4,                 # 前馈网络的隐藏层倍数
        num_scale: int = 5,               # 视觉特征的尺度数量（EVA-CLIP 的层数）
        enable_face_enhancer: bool = False, # 是否启用面部特征增强（默认关闭，通过命令行控制）
    ):
        # ==================== 调用父类初始化方法 ====================
        # LocalFacialExtractor 继承自 nn.Module（PyTorch 的基础模块类）
        # super().__init__() 调用 torch.nn.Module.__init__()
        #
        # 【继承关系】：
        # LocalFacialExtractor -> torch.nn.Module
        #
        # 【torch.nn.Module 提供什么功能？】
        # 1. 参数管理：自动追踪所有 nn.Parameter 和子模块
        # 2. 设备管理：.to(device), .cuda(), .cpu() 等方法
        # 3. 数据类型转换：.float(), .half(), .bfloat16() 等方法
        # 4. 训练/评估模式：.train(), .eval() 方法
        # 5. 参数访问：.parameters(), .named_parameters() 等方法
        # 6. 状态保存/加载：.state_dict(), .load_state_dict() 方法
        # 7. 前向传播钩子：register_forward_hook() 等方法
        #
        # 如果不调用 super().__init__()，这些功能都无法使用！
        super().__init__()

        # ==================== 存储配置参数 ====================
        self.num_id_token = num_id_token      # 身份 token 数量（5个）
        self.vit_dim = vit_dim                # 视觉特征维度（1024）
        self.num_queries = num_queries        # 查询数量（32个）
        self.enable_face_enhancer = enable_face_enhancer  # 是否启用增强模块
        
        # 验证深度可以被尺度数整除
        assert depth % num_scale == 0
        self.depth = depth // num_scale       # 每个尺度使用的层数（10 // 5 = 2）
        self.num_scale = num_scale            # 尺度数量（5个）
        scale = vit_dim**-0.5                 # 初始化缩放因子（1/sqrt(1024)）

        # ==================== 可学习的查询嵌入 ====================
        # 这些查询是"问题"，用来从输入特征中提取信息
        # 形状：[1, 32, 1024] - 32个查询，每个1024维
        # 这些查询会在训练过程中学习如何提取有用的面部特征
        self.latents = nn.Parameter(torch.randn(1, num_queries, vit_dim) * scale)
        
        # ==================== 输出投影层 ====================
        # 这是一个可学习的线性投影矩阵，用于将融合后的特征投影到输出维度
        #
        # 【作用】：
        # 在 forward 方法的最后，将处理后的查询特征（存储在 latents 变量中）从 vit_dim（1024维）投影到 output_dim（2048维）
        # 这样可以让模型学习如何将内部特征表示转换为最终需要的输出格式
        
        # 【参数说明】：
        # - vit_dim: 输入维度（1024）- 来自 EVA-CLIP 的视觉特征维度
        # - output_dim: 输出维度（2048）- 最终输出的特征维度
        # - scale: 初始化缩放因子（1/sqrt(1024) ≈ 0.031）- 用于控制初始权重的大小
        #
        # 【形状】：
        # proj_out: [1024, 2048] - 投影矩阵
        # 输入: [batch, 32, 1024] - 32个查询，每个1024维
        # 输出: [batch, 32, 2048] - 32个查询，每个2048维
        #
        #
        # 【为什么需要投影？】
        # 1. 维度匹配：将内部特征维度（1024）转换为输出维度（2048）
        # 2. 特征变换：允许模型学习如何将融合后的特征转换为最终表示
        # 3. 下游兼容：输出维度（2048）需要与后续的 PerceiverCrossAttention 模块匹配
        self.proj_out = nn.Parameter(scale * torch.randn(vit_dim, output_dim))

        # ==================== 面部特征增强模块（可选）====================
        # 这个模块通过 2D 卷积进一步处理查询特征，提升特征质量
        if self.enable_face_enhancer:
            # 创建 EfficientViMBlock 实例
            self.face_enhancer = EfficientViMBlock(
                dim=vit_dim,  # 1024 - 特征维度
                mlp_ratio=2.0,  # MLP 的扩展倍数
                ssd_expand=1,  # SSD（State Space Dimension）扩展因子
                state_dim=min(64, vit_dim // 16)  # 自适应 state_dim（64）
            )
            # 初始化为小权重，确保训练稳定性
            # self.face_enhancer.parameters() 返回模块中所有可训练参数（nn.Parameter）的迭代器
            # mixer（HSMSSD）的参数
            # norm（LayerNorm1D）的参数
            # dwconv1、dwconv2（ConvLayer2D）的参数
            # ffn（FFN）的参数
            # alpha（LayerScale 系数，第389行）的参数
            for param in self.face_enhancer.parameters():
                # param.dim() 返回参数的维度数（不是形状）
                # param.dim() > 1：多维参数（通常是权重矩阵）
                # 权重值是随机的，不是固定为 0.02，每个权重元素都是从 U(-a, a) 中独立随机采样
                # gain=1.0：范围约 [-0.044, 0.044]
                # gain=0.02：范围约 [-0.0009, 0.0009]（约 50 倍缩小）
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param, gain=0.02)
                else:
                    #把所有满足 param.dim() <= 1 的参数初始化为 0.0，主要包括一维参数（标量参数很少见）
                    nn.init.constant_(param, 0.0)
            
            # ==================== 门控融合机制 ====================
            # 用于控制增强特征与原始特征的融合比例
            # 初始值 0.1 表示开始时主要使用原始特征，逐渐增加增强特征的比例
            self.enhancer_gate = nn.Parameter(torch.tensor(0.1))

        # ==================== Perceiver 层堆栈 ====================
        # 【设计思想】：
        # 使用 Perceiver 架构，通过可学习的查询（latents）来"询问"输入特征（身份+视觉）
        # 每个尺度会使用 depth // num_scale 层（默认 depth=10, num_scale=5，所以每尺度 2 层）
        #
        # 【层结构】：
        # 每层包含两个组件：
        # 1. PerceiverAttention: 交叉注意力层，让查询关注输入特征
        # 2. FeedForward: 前馈网络，进行非线性特征变换
        #
        # 【创建过程】：
        # - 总共创建 depth 层（默认 10 层）
        # - 这些层会被分配给 5 个尺度，每个尺度使用 2 层
        # - 在 forward 中，通过切片访问：self.layers[i * self.depth : (i + 1) * self.depth]
        #
        # 【使用方式】（在 forward 方法中）：
        # for i in range(self.num_scale):  # 遍历 5 个尺度
        #     for attn, ff in self.layers[i * self.depth : (i + 1) * self.depth]:  # 每个尺度使用 2 层
        #         latents = attn(ctx_feature, latents) + latents  # 注意力
        #         latents = ff(latents) + latents  # 前馈网络
        #
        # 【层分配示例】（depth=10, num_scale=5）：
        # - 尺度 0: 使用 layers[0:2]  (第 0, 1 层)
        # - 尺度 1: 使用 layers[2:4]  (第 2, 3 层)
        # - 尺度 2: 使用 layers[4:6]  (第 4, 5 层)
        # - 尺度 3: 使用 layers[6:8]  (第 6, 7 层)
        # - 尺度 4: 使用 layers[8:10] (第 8, 9 层)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        # ==================== PerceiverAttention ====================
                        # 交叉注意力层，实现 Perceiver 架构的核心机制
                        #
                        # 【工作原理】：
                        # - Query: 来自 latents（可学习查询）[batch, 37, 1024]
                        # - Key/Value: 来自 ctx_feature（身份token + 视觉特征）[batch, 5+seq_len, 1024]
                        # - 输出: 更新后的 latents [batch, 37, 1024]
                        #
                        # 【作用】：
                        # 让可学习查询"询问"输入特征，从身份和视觉特征中提取有用信息
                        # 这样查询可以学习如何融合身份向量和视觉特征
                        #
                        # 【参数】：
                        # - dim: 特征维度（1024）
                        # - dim_head: 每个注意力头的维度（64）
                        # - heads: 注意力头的数量（16）
                        PerceiverAttention(dim=vit_dim, dim_head=dim_head, heads=heads),
                        
                        # ==================== FeedForward ====================
                        # 标准的前馈网络，进行非线性特征变换
                        #
                        # 【结构】：
                        # LayerNorm -> Linear(1024 -> 4096) -> GELU -> Linear(4096 -> 1024)
                        #
                        # 【作用】：
                        # 1. LayerNorm: 归一化，稳定训练
                        # 2. Linear(1024 -> 4096): 扩展维度，增加表达能力（ff_mult=4）
                        # 3. GELU: 激活函数，引入非线性
                        # 4. Linear(4096 -> 1024): 压缩回原始维度
                        #
                        # 【为什么需要前馈网络？】
                        # - 注意力层主要进行特征融合，前馈网络进行特征变换
                        # - 两者配合，既融合信息又进行非线性变换
                        # - 这是 Transformer 架构的标准设计
                        nn.Sequential(
                            nn.LayerNorm(vit_dim),  # 归一化
                            nn.Linear(vit_dim, vit_dim * ff_mult, bias=False),  # 1024 -> 4096
                            nn.GELU(),  # 激活函数
                            nn.Linear(vit_dim * ff_mult, vit_dim, bias=False),  # 4096 -> 1024
                        ),
                    ]
                )
            )

        # ==================== 视觉特征映射层（5个尺度）====================
        # 为每个尺度的 EVA-CLIP 特征创建独立的映射层
        # 这些映射层将不同层的视觉特征映射到统一的特征空间
        # 结构：Linear -> LayerNorm -> LeakyReLU -> Linear -> LayerNorm -> LeakyReLU -> Linear
        for i in range(num_scale):
            setattr(
                self,
                f"mapping_{i}",
                nn.Sequential(
                    nn.Linear(vit_dim, vit_dim),  # 1024 -> 1024
                    nn.LayerNorm(vit_dim),
                    nn.LeakyReLU(),
                    nn.Linear(vit_dim, vit_dim),  # 1024 -> 1024
                    nn.LayerNorm(vit_dim),
                    nn.LeakyReLU(),
                    nn.Linear(vit_dim, vit_dim),  # 1024 -> 1024
                ),
            )

        # ==================== 身份嵌入映射层 ====================
        # 将 InsightFace 的身份向量（1280维）映射为多个身份 token（5个，每个1024维）
        # 结构：Linear(1280 -> 1024) -> LayerNorm -> LeakyReLU 
        #     -> Linear(1024 -> 1024) -> LayerNorm -> LeakyReLU 
        #     -> Linear(1024 -> 5120)  # 5个token × 1024维 = 5120
        self.id_embedding_mapping = nn.Sequential(
            nn.Linear(id_dim, vit_dim),  # 1280 -> 1024
            nn.LayerNorm(vit_dim),
            nn.LeakyReLU(),
            nn.Linear(vit_dim, vit_dim),  # 1024 -> 1024
            nn.LayerNorm(vit_dim),
            nn.LeakyReLU(),
            nn.Linear(vit_dim, vit_dim * num_id_token),  # 1024 -> 5120 (5 × 1024)
        )

    def forward(self, id_embeds: torch.Tensor, vit_hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """
        前向传播：融合身份向量和视觉特征，生成面部特征
        
        Args:
            id_embeds: [batch, id_dim] - InsightFace 的身份向量（Face ID）
            vit_hidden_states: List[[batch, seq_len, vit_dim]] - EVA-CLIP 的多层视觉特征（5个尺度）
        
        Returns:
            latents: [batch, num_queries, output_dim] - 融合后的面部特征
        """
        # ==================== 步骤1：准备可学习查询 ====================
        # 将可学习查询扩展到批次大小
        # 形状：[1, 32, 1024] -> [batch, 32, 1024]
        latents = self.latents.repeat(id_embeds.size(0), 1, 1)

        # ==================== 步骤2：映射身份嵌入为身份 token ====================
        # 【重要：不是简单的复制！】
        # 不是把身份向量复制5份，而是通过神经网络映射成5个不同的 token
        #
        # 过程：
        # 1. 输入：[batch, 1280] - InsightFace 的身份向量（Face ID）
        # 2. 通过 id_embedding_mapping 网络：
        #    - Linear(1280 -> 1024) -> LayerNorm -> LeakyReLU
        #    - Linear(1024 -> 1024) -> LayerNorm -> LeakyReLU  
        #    - Linear(1024 -> 5120)  # 5个token × 1024维 = 5120
        # 3. 输出：[batch, 5120] - 展开的5个token
        # 4. Reshape：[batch, 5120] -> [batch, 5, 1024] - 5个不同的身份 token
        #
        # 【为什么不是复制？】
        # - 每个 token 都是通过神经网络学习得到的，不是简单的复制
        # - 5个 token 可以表示身份的不同方面（如：整体特征、局部特征、表情等）
        # - 通过神经网络映射，可以让模型学习如何将身份信息分解为多个互补的表示
        #
        id_embeds = self.id_embedding_mapping(id_embeds)  # [batch, 1280] -> [batch, 5120]
        id_embeds = id_embeds.reshape(-1, self.num_id_token, self.vit_dim)  # [batch, 5120] -> [batch, 5, 1024]

        # ==================== 步骤3：拼接身份 token 和查询 ====================
        # 【关键设计：为什么查询要和身份token拼接？】
        #
        # 【拼接操作】：
        # 将身份 token 与可学习查询拼接
        # 形状：[batch, 32, 1024] + [batch, 5, 1024] -> [batch, 37, 1024]
        # 顺序：[查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
        latents = torch.cat((latents, id_embeds), dim=1)

        # ==================== 步骤4：多尺度处理（核心循环）====================
        # 这是 LocalFacialExtractor 的核心处理流程，对每个尺度的 EVA-CLIP 特征进行处理
        #
        # 【多尺度处理的意义】：
        # EVA-CLIP 的不同层提取了不同抽象层次的视觉特征：
        # - 浅层：边缘、纹理等低级特征
        # - 中层：形状、结构等中级特征
        # - 深层：语义、概念等高级特征
        # 通过多尺度处理，可以融合这些不同层次的特征，获得更丰富的面部表示
        #
        # 【处理流程】：
        # 对每个尺度（共 5 个尺度）：
        # 1. 映射视觉特征到统一空间
        # 2. 拼接身份 token 和视觉特征作为上下文
        # 3. 通过 Perceiver 层融合信息（每个尺度 2 层）
        #
        # 【层分配】：
        # - 尺度 0: 使用 layers[0:2]   (第 0, 1 层)
        # - 尺度 1: 使用 layers[2:4]   (第 2, 3 层)
        # - 尺度 2: 使用 layers[4:6]   (第 4, 5 层)
        # - 尺度 3: 使用 layers[6:8]   (第 6, 7 层)
        # - 尺度 4: 使用 layers[8:10]  (第 8, 9 层)
        for i in range(self.num_scale):
            # ==================== 步骤4.1：映射当前尺度的视觉特征 ====================
            # 使用对应尺度的映射层将 EVA-CLIP 特征映射到统一特征空间
            # 
            # 【作用】：
            # - 不同层的 EVA-CLIP 特征可能在不同的特征空间中
            # - 映射层将它们映射到统一的 vit_dim（1024）维空间
            # - 这样不同尺度的特征可以在同一个空间中进行融合
            #
            # 【映射层结构】：
            # Linear(1024 -> 1024) -> LayerNorm -> LeakyReLU 
            # -> Linear(1024 -> 1024) -> LayerNorm -> LeakyReLU 
            # -> Linear(1024 -> 1024)
            #
            # 【输入输出】：
            # 输入: vit_hidden_states[i] - 第 i 个尺度的 EVA-CLIP 特征 [batch, seq_len, 1024]
            # 输出: vit_feature - 映射后的视觉特征 [batch, seq_len, 1024]
            vit_feature = getattr(self, f"mapping_{i}")(vit_hidden_states[i])
            
            # ==================== 步骤4.2：拼接身份 token 和视觉特征 ====================
            # 【关键设计：为什么视觉特征要和身份token拼接？】
            #
            # 【拼接内容】：
            # - id_embeds: [batch, 5, 1024] - 5个身份 token（来自 InsightFace）
            # - vit_feature: [batch, seq_len, 1024] - 当前尺度的视觉特征（来自 EVA-CLIP）
            #
            # 【拼接结果】：
            # ctx_feature: [batch, 5+seq_len, 1024] - 上下文特征
            # 顺序：[身份token₁, ..., 身份token₅, 视觉特征₁, ..., 视觉特征ₙ]
            ctx_feature = torch.cat((id_embeds, vit_feature), dim=1)

            # ==================== 步骤4.3：通过 Perceiver 层处理 ====================
            # 对当前尺度使用对应的 Perceiver 层（每个尺度 2 层）
            #
            # 【层切片详解】：
            # 这是 Python 的列表切片语法，用于从 layers 列表中选择对应的层
            #
            # 【切片公式】：
            # self.layers[i * self.depth : (i + 1) * self.depth]
            #
            # 【参数说明】：
            # - i: 当前尺度的索引（0, 1, 2, 3, 4）
            # - self.depth: 每个尺度使用的层数（depth // num_scale = 10 // 5 = 2）
            # - self.layers: 包含所有层的列表（共 10 层）
            #
            # 【层分配总结】：
            # - 尺度 0: 使用 layers[0:2]   (第 0, 1 层) - 处理第 1 个尺度的特征
            # - 尺度 1: 使用 layers[2:4]   (第 2, 3 层) - 处理第 2 个尺度的特征
            # - 尺度 2: 使用 layers[4:6]   (第 4, 5 层) - 处理第 3 个尺度的特征
            # - 尺度 3: 使用 layers[6:8]   (第 6, 7 层) - 处理第 4 个尺度的特征
            # - 尺度 4: 使用 layers[8:10]  (第 8, 9 层) - 处理第 5 个尺度的特征
            #
            # 【为什么这样分配？】
            # 1. 每个尺度使用独立的层，可以学习不同抽象层次的特征融合方式
            # 2. 浅层特征（尺度 0-1）使用前面的层，深层特征（尺度 3-4）使用后面的层
            # 3. 这样可以让模型逐步从低级特征融合到高级特征
            #
            # 【每层的处理】：
            # 1. PerceiverAttention: 查询（latents）关注上下文（ctx_feature）
            # 2. FeedForward: 非线性特征变换
            for attn, ff in self.layers[i * self.depth : (i + 1) * self.depth]:
                # ==================== PerceiverAttention ====================
                # 交叉注意力层，实现 Perceiver 架构的核心机制
                #
                # 【工作原理】：
                # - Query: 来自 latents（可学习查询）[batch, 37, 1024]
                #   - 包含 32 个可学习查询 + 5 个身份 token
                #   - 顺序：[查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
                #
                # - Key/Value: 在 PerceiverAttention 内部通过拼接构建
                #   - 输入1: ctx_feature [batch, 5+seq_len, 1024]
                #     * 包含 5 个身份 token + 当前尺度的视觉特征
                #     * 顺序：[身份token₁, ..., 身份token₅, 视觉特征₁, ..., 视觉特征ₙ]
                #   - 输入2: latents [batch, 37, 1024]
                #     * 包含 32 个查询 + 5 个身份 token
                #     * 顺序：[查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
                #   - Key/Value: [ctx_feature, latents] 拼接后 [batch, 5+seq_len+37, 1024]
                #     * 顺序：[身份token₁, ..., 身份token₅, 视觉特征₁, ..., 视觉特征ₙ,
                #             查询₁, ..., 查询₃₂, 身份token₁, ..., 身份token₅]
                # 【残差连接】：
                # latents = attention(ctx_feature, latents) + latents
                # - 保留原始信息，添加新提取的信息
                # - 有助于梯度流动和训练稳定性
                #
                # ==================== 方法调用详解 ====================
                # 【attn 是什么？】
                # attn 是 PerceiverAttention 的实例，来自 self.layers
                # - self.layers 是一个 nn.ModuleList，包含多个层
                # - 每个层是一个 nn.ModuleList，包含 [PerceiverAttention, FeedForward]
                # - 在循环中解包：for attn, ff in self.layers[...]
                #   * attn: PerceiverAttention 实例
                #   * ff: FeedForward 实例
                #
                # 【attn(ctx_feature, latents) 调用了什么方法？】
                # 在 PyTorch 中，对 nn.Module 实例进行函数调用会触发 __call__ 方法
                # nn.Module.__call__ 内部会调用 forward 方法
                #
                # 所以 attn(ctx_feature, latents) 等价于：
                # 1. attn.__call__(ctx_feature, latents)  # PyTorch 的魔法方法
                # 2. 内部调用 attn.forward(ctx_feature, latents)  # 实际执行的方法
                #
                # 【PerceiverAttention.forward 方法定义位置】：
                # 定义在 models/transformer_consisid.py 第 349 行
                # def forward(self, image_embeds: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
                #
                # 【参数对应关系】：
                # - ctx_feature → image_embeds (第一个参数)
                # - latents → latents (第二个参数)
                #
                # 【forward 方法做了什么？】
                # 1. 归一化：对 image_embeds 和 latents 分别进行 LayerNorm
                # 2. 生成 Q、K、V：
                #    - Q = self.to_q(latents)  # 从 latents 生成 Query
                #    - K, V = self.to_kv([image_embeds, latents])  # 从拼接后的输入生成 Key/Value
                # 3. 多头注意力计算：
                #    - 计算注意力权重：weight = softmax(Q @ K^T / sqrt(dim_head))
                #    - 加权求和：output = weight @ V
                # 4. 输出投影：return self.to_out(output)
                #
                # 【返回值】：
                # 返回更新后的 latents，形状 [batch, 37, 1024]
                # 这个输出会通过残差连接与原始 latents 相加
                latents = attn(ctx_feature, latents) + latents  #attn方法是 PerceiverAttention 的实例，每次调用 attn(ctx_feature, latents) 都会归一化输入
                
                # ==================== FeedForward ====================
                # 前馈网络，进行非线性特征变换
                #
                # 【结构】：
                # LayerNorm -> Linear(1024 -> 4096) -> GELU -> Linear(4096 -> 1024)
                #
                # 【作用】：
                # 1. LayerNorm: 归一化，稳定训练
                # 2. Linear(1024 -> 4096): 扩展维度，增加表达能力（ff_mult=4）
                # 3. GELU: 激活函数，引入非线性
                # 4. Linear(4096 -> 1024): 压缩回原始维度
                #
                # 【为什么需要前馈网络？】
                # - 注意力层主要进行特征融合，前馈网络进行特征变换
                # - 两者配合，既融合信息又进行非线性变换
                # - 这是 Transformer 架构的标准设计
                #
                # 【残差连接】：
                # latents = ff(latents) + latents
                # - 保留注意力处理后的信息，添加非线性变换
                # - 有助于梯度流动和训练稳定性
                latents = ff(latents) + latents  #ff方法是 FeedForward 的实例，每次调用 ff(latents) 都会先归一化

        # ==================== 步骤6：保留查询部分 ====================
        # 【五个CLIP特征尺度经过Perceiver之后的处理流程】
        #
        # 在完成所有5个尺度的Perceiver处理之后，latents已经融合了：
        # - 5个尺度的EVA-CLIP视觉特征（不同抽象层次）
        # - 5个身份token（来自InsightFace）
        # - 32个可学习查询（逐步更新，包含了融合后的信息）
        #
        # 此时 latents 的形状：[batch, 37, 1024]
        # - 前32个：可学习查询（已融合所有尺度的信息）
        # - 后5个：身份token（辅助信息，不再需要）
        #
        # 【为什么只保留查询部分？】
        # - 可学习查询是最终输出，已经融合了所有信息
        # - 身份token只是辅助信息，用于在Perceiver中提供上下文
        # - 最终输出只需要32个查询特征，不需要身份token
        #
        # 只保留可学习查询部分，丢弃身份 token
        # 形状：[batch, 37, 1024] -> [batch, 32, 1024]
        latents = latents[:, : self.num_queries]
        
        # ==================== 步骤7：面部特征增强（可选）====================
        # 【在融合所有尺度信息之后，进一步进行特征增强】
        #
        # 此时 latents 已经包含了：
        # - 融合了5个CLIP尺度的视觉特征
        # - 融合了身份信息
        # - 输入：latents 形状为 [batch, 32, 1024]（32个查询，每个1024维）
        
        if self.enable_face_enhancer:
            # 保存原始 latents 用于残差连接，这里输入的latents是已经进行归一化之后的
            original_latents = latents
            
            # 将 3D tensor [B, 32, 1024] 转换为 4D tensor [B, 1024, 4, 8]
            # 这样可以使用 2D 卷积进行空间增强
            B, N, C = latents.shape  # B, 32, 1024
            
            # 确保 num_queries 可以完美 reshape 成 2D（32 = 4 × 8）
            H, W = 4, 8
            assert N == H * W, f"num_queries ({N}) must equal H*W ({H*W}) for 2D reshaping"
            
            # latents: [B, 32, 1024]
            # permute(0, 2, 1): [B, 32, 1024] → [B, 1024, 32]
            # reshape(B, C, H, W): [B, 1024, 32] → [B, 1024, 4, 8]
            # 将32个查询视为 4×8 的空间布局，便于捕获空间关系
            latents_2d = latents.permute(0, 2, 1).reshape(B, C, H, W)  # [B, 1024, 4, 8]
            
            # 通过面部特征增强模块（2D 卷积处理），从这里开始交给EfficientBlock模块工作，这时输入是4*8的了。
            # 输出：[B, 1024, 4, 8]（形状不变）
            enhanced_latents_2d = self.face_enhancer(latents_2d)  # [B, 1024, 4, 8]
            
            # enhanced_latents_2d: [B, 1024, 4, 8]
            # reshape(B, C, N): [B, 1024, 4, 8] → [B, 1024, 32]
            # permute(0, 2, 1): [B, 1024, 32] → [B, 32, 1024]
            # 恢复为 [B, 32, 1024]，与原始 latents 形状一致
            enhanced_latents = enhanced_latents_2d.reshape(B, C, N).permute(0, 2, 1)  # [B, 32, 1024]
            
            # ==================== 门控融合 ====================
            # 使用门控机制融合原始特征和增强特征
            # gate_weight 初始值 0.1，通过 sigmoid 确保在 [0, 1] 范围内
            # 这样可以在训练过程中逐渐增加增强特征的比例
            gate_weight = torch.sigmoid(self.enhancer_gate) #enhancer_gate 是可训练的参数，初始值为0.1
            latents = (1 - gate_weight) * original_latents + gate_weight * enhanced_latents
        
        # ==================== 步骤8：输出投影（最终输出）====================
        # 【将融合后的特征投影到输出维度，准备用于后续的PerceiverCrossAttention】
        #
        # 【处理流程总结】：
        # 1. 五个CLIP特征尺度 → 通过Perceiver层（每个尺度2层）→ 融合到latents中
        # 2. 保留查询部分 → 丢弃身份token → 得到32个融合后的查询
        # 3. 面部特征增强（可选）→ 2D卷积进一步处理 → 提升特征质量
        # 4. 输出投影 → 从1024维投影到2048维 → 准备用于后续模块
        #
        # 【说明】：
        # - latents 是变量名，存储融合后的查询特征
        # - 此时 latents 的维度是 [batch, 32, vit_dim] = [batch, 32, 1024]
        # - 通过 proj_out 投影矩阵，将维度从 vit_dim（1024）投影到 output_dim（2048）
        #
        # 【矩阵乘法】：
        # latents: [batch, 32, 1024]  # 融合了所有5个CLIP尺度的特征（32个查询，每个1024维）
        # proj_out: [1024, 2048]      # 投影矩阵
        # 结果: [batch, 32, 2048]    # 投影后的特征（32个查询，每个2048维）
        latents = latents @ self.proj_out
        return latents


class PerceiverCrossAttention(nn.Module):
    """
    PerceiverCrossAttention - 用于将 LFE 输出注入到视频 token 中的交叉注意力模块
    
    【设计思想】：
    这是 ConsisID 中用于身份注入的关键模块。它将 LocalFacialExtractor (LFE) 提取的面部特征
    注入到视频生成过程中，确保生成的人脸保持身份一致性。
    
    【与 PerceiverAttention 的区别】：
    1. PerceiverAttention（在 LFE 内部）：
       - Query: 来自 latents（32个查询 + 5个身份token）
       - Key/Value: 来自 [ctx_feature, latents] 的拼接
       - 作用：让查询"询问"身份和视觉特征，融合信息
       
    2. PerceiverCrossAttention（在 Transformer 中）：
       - Query: 来自视频 token（hidden_states）
       - Key/Value: 来自 LFE 输出（image_embeds，32个查询向量）
       - 作用：让视频 token"询问"LFE 提取的面部特征，注入身份信息
    
    【在 ConsisID 中的使用位置】：
    在 ConsisIDTransformer3DModel 的 forward 方法中，每隔 cross_attn_interval 层，
    会调用 PerceiverCrossAttention 将 LFE 输出注入到视频 token 中：
    ```
    hidden_states = hidden_states + self.local_face_scale * self.perceiver_cross_attention[ca_idx](
        valid_face_emb, hidden_states
    )
    ```
    
    【关键设计】：
    - Query 来自视频 token（需要身份信息的"询问者"）
    - Key/Value 来自 LFE 输出（提供身份信息的"回答者"）
    - 通过交叉注意力，视频 token 可以选择性地关注不同的面部特征
    """
    def __init__(
        self, 
        dim: int = 3072, 
        dim_head: int = 128, 
        heads: int = 16, 
        kv_dim: int = 2048,
        # 🆕 MoH 参数
        enable_moh: bool = False,              # 是否启用 MoH 模块
        moh_num_heads: int = None,            # MoH 的注意力头数（None = 使用 heads）
        moh_head_dim: int = None,             # MoH 的每个头维度（None = 使用 dim_head）
        moh_shared_head: int = None,          # MoH 的共享头数量（None = num_heads//2）
        moh_routed_head: int = None,          # MoH 的路由头数量（None = num_heads//2）
        moh_qkv_bias: bool = False,           # MoH 的 QKV 是否使用偏置
        moh_attn_drop: float = 0.0,           # MoH 的注意力 dropout
        moh_proj_drop: float = 0.0,           # MoH 的输出投影 dropout
    ):
        """
        初始化 PerceiverCrossAttention 模块
        
        Args:
            dim: Query 的维度（视频 token 的维度，默认 3072）
            dim_head: 每个注意力头的维度（默认 128）
            heads: 注意力头的数量（默认 16）
            kv_dim: Key/Value 的维度（LFE 输出的维度，默认 2048）
            # 🆕 MoH 相关参数
            enable_moh: 是否启用 MoH 并联分支
            moh_num_heads: MoH 的头数（None = 自动使用 heads）
            moh_head_dim: MoH 的头维度（None = 自动使用 dim_head）
            moh_shared_head: MoH 的共享头数量（None = 自动计算 num_heads//2）
            moh_routed_head: MoH 的路由头数量（None = 自动计算 num_heads//2）
            moh_qkv_bias: MoH 是否使用偏置
            moh_attn_drop: MoH 的注意力 dropout
            moh_proj_drop: MoH 的输出投影 dropout
        """
        super().__init__()
        
        # ==================== 保存 Perceiver 的配置 ====================
        self.dim = dim
        self.dim_head = dim_head
        self.heads = heads
        self.kv_dim = kv_dim

        # ==================== 注意力缩放因子 ====================
        # 【数学原理】：
        # 与 PerceiverAttention 相同，使用 dim_head**-0.5 = 1/sqrt(dim_head) 作为缩放因子
        # 例如：dim_head=128 时，scale = 1/sqrt(128) ≈ 0.088
        #
        # 【为什么需要缩放？】
        # 防止点积值过大，导致 softmax 后的分布过于尖锐，影响梯度传播
        self.scale = dim_head**-0.5
        
        # ==================== 注意力头相关参数 ====================
        self.dim_head = dim_head  # 每个注意力头的维度（128）
        self.heads = heads        # 注意力头的数量（16）
        
        # ==================== 内部维度计算 ====================
        # inner_dim 是经过多头注意力后的总维度
        # 例如：dim_head=128, heads=16 时，inner_dim = 128 * 16 = 2048
        # 注意：这里 inner_dim = 2048，与 kv_dim 相同，但与 dim (3072) 不同
        inner_dim = dim_head * heads

        # ==================== 归一化层 ====================
        # 【LayerNorm 的作用】：
        # 1. 稳定训练：归一化可以防止激活值过大或过小
        # 2. 加速收敛：归一化后的数据分布更稳定，有利于梯度下降
        # 3. 减少内部协变量偏移：减少训练过程中数据分布的变化
        #
        # 【两个归一化层】：
        # - norm1: 用于归一化 image_embeds（Key/Value 侧的输入，维度 kv_dim=2048）
        # - norm2: 用于归一化 hidden_states（Query 侧的输入，维度 dim=3072）
        #
        # 【为什么需要两个归一化层？】
        # image_embeds 和 hidden_states 来自不同的特征空间，维度也不同：
        # - image_embeds: [batch, 32, 2048] - LFE 输出
        # - hidden_states: [batch, num_video_tokens, 3072] - 视频 token
        # 需要分别归一化
        self.norm1 = nn.LayerNorm(dim if kv_dim is None else kv_dim)  # 归一化 kv_dim (2048)
        self.norm2 = nn.LayerNorm(dim)  # 归一化 dim (3072)

        # ==================== 线性投影层 ====================
        # 【to_q: Query 投影层】
        # 将视频 token（hidden_states）投影到 Query 空间
        # 输入维度：dim (3072) - 视频 token 的维度
        # 输出维度：inner_dim (dim_head * heads = 128 * 16 = 2048)
        # 无偏置项（bias=False），这是 Transformer 的标准做法
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        
        # 【to_kv: Key/Value 投影层】
        # 将 LFE 输出（image_embeds）投影到 Key 和 Value 空间
        # 输入维度：kv_dim (2048) - LFE 输出的维度
        # 输出维度：inner_dim * 2 (2048 * 2 = 4096)
        # 然后通过 chunk(2) 分成 Key 和 Value，每个都是 2048 维
        # 无偏置项（bias=False）
        self.to_kv = nn.Linear(dim if kv_dim is None else kv_dim, inner_dim * 2, bias=False)
        
        # 【to_out: 输出投影层】
        # 将多头注意力的输出投影回视频 token 的维度
        # 输入维度：inner_dim (2048)
        # 输出维度：dim (3072) - 与输入视频 token 的维度相同
        # 无偏置项（bias=False）
        self.to_out = nn.Linear(inner_dim, dim, bias=False)    
            
            

    def forward(self, image_embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        PerceiverCrossAttention 的前向传播。
        
        【这是用于注入 LFE 输出的交叉注意力模块】
        
        输入：
        - image_embeds: LFE 的输出，形状 [batch, 32, 2048]
          （来自 LocalFacialExtractor，融合了 InsightFace 身份向量和 EVA-CLIP 视觉特征）
          【这32个查询向量的含义】：
          - 每个查询向量代表融合后的面部特征的一个方面
          - 可能包括：整体身份、局部特征（眼睛、鼻子、嘴巴等）、表情、神态等
          - 模型在训练过程中自动学习如何分配这32个查询的语义
        - hidden_states: 视频 token，形状 [batch, num_video_tokens, 3072]
          （来自 Transformer 的隐藏状态）
        
        计算过程：
        1. 视频 token（hidden_states）作为 Query - "我想知道什么面部特征？"
        2. LFE 输出（image_embeds，32个查询向量）作为 Key 和 Value - "这是可用的面部特征"
        3. 通过交叉注意力，让视频 token 关注 LFE 提取的面部特征
           - 每个视频 token 可以根据需要关注不同的查询向量
           - 例如：眼睛区域的视频 token 可能更关注眼睛相关的查询
           - 例如：嘴巴区域的视频 token 可能更关注嘴巴相关的查询
        4. 输出会被添加到原始 hidden_states 中，实现身份注入
        
        返回：更新后的视频 token 特征（已包含身份信息）
        """
        # ==================== 步骤1：归一化 ====================
        # 【作用】：
        # 对输入进行归一化，稳定训练过程
        # - image_embeds: 归一化 LFE 输出（Key/Value 侧的输入）
        # - hidden_states: 归一化视频 token（Query 侧的输入）
        #
        # 【LayerNorm 的计算】：
        # 对每个样本的每个特征维度进行归一化：
        # normalized = (x - mean(x)) / sqrt(var(x) + eps)
        # 这样可以确保每个特征维度的均值为0，方差为1
        image_embeds = self.norm1(image_embeds)  # [batch, 32, 2048] -> [batch, 32, 2048]
        hidden_states = self.norm2(hidden_states)  # [batch, num_video_tokens, 3072] -> [batch, num_video_tokens, 3072]

        # ==================== 获取批次和序列长度 ====================
        # 从 hidden_states 的形状中提取批次大小和序列长度
        # hidden_states 形状：[batch, num_video_tokens, 3072]
        # - batch_size: 批次大小
        # - seq_len: 序列长度（视频 token 的数量，例如 17550）
        batch_size, seq_len, _ = hidden_states.shape

        # ==================== 步骤2：生成 Q、K、V ====================
        # 【关键设计：与 PerceiverAttention 的区别】
        #
        # PerceiverAttention（在 LFE 内部）：
        # - Query: 来自 latents（32个查询 + 5个身份token）
        # - Key/Value: 来自 [ctx_feature, latents] 的拼接
        #
        # PerceiverCrossAttention（在 Transformer 中）：
        # - Query: 来自视频 token（hidden_states）
        # - Key/Value: 直接来自 LFE 输出（image_embeds）
        #   * 不需要拼接，因为 Key/Value 只来自 image_embeds
        #
        # 【Query 生成】：
        # query = self.to_q(hidden_states)
        # - 输入：hidden_states [batch, num_video_tokens, 3072]
        # - 输出：query [batch, num_video_tokens, 2048]
        # - 含义：每个视频 token 生成一个 Query，用于"询问"面部特征
        query = self.to_q(hidden_states)
        
        # 【Key/Value 生成】：
        # key, value = self.to_kv(image_embeds).chunk(2, dim=-1)
        # - 输入：image_embeds [batch, 32, 2048] - LFE 输出的32个查询向量
        # - 中间：self.to_kv(image_embeds) [batch, 32, 4096] - 投影后的特征
        # - 输出：
        #   * key: [batch, 32, 2048] - 32个面部特征作为 Key
        #   * value: [batch, 32, 2048] - 32个面部特征作为 Value
        # - 含义：32个面部特征向量作为"回答者"，提供身份信息
        #
        # 【为什么不需要拼接？】
        # 在 PerceiverAttention 中，Key/Value 需要拼接 [ctx_feature, latents]，
        # 因为要让查询之间可以相互关注。但在 PerceiverCrossAttention 中，
        # 视频 token 只需要关注 LFE 输出的面部特征，不需要关注其他视频 token，
        # 所以 Key/Value 直接来自 image_embeds 即可。
        key, value = self.to_kv(image_embeds).chunk(2, dim=-1)

        # ==================== 步骤3：重塑为多头注意力格式 ====================
        # 【多头注意力的原理】：
        # 将 Q、K、V 分成多个"头"（heads），每个头独立计算注意力
        # 这样可以并行处理多个不同的注意力模式，提高模型的表达能力
        #
        # 【重塑过程】：
        # 原始形状：
        #   query: [batch, num_video_tokens, inner_dim] = [batch, 17550, 2048]
        #   key:   [batch, 32, inner_dim] = [batch, 32, 2048]
        #   value: [batch, 32, inner_dim] = [batch, 32, 2048]
        #
        # 重塑后形状：
        #   query: [batch, heads, num_video_tokens, dim_head] = [batch, 16, 17550, 128]
        #   key:   [batch, heads, 32, dim_head] = [batch, 16, 32, 128]
        #   value: [batch, heads, 32, dim_head] = [batch, 16, 32, 128]
        #
        # 【reshape 和 transpose 的作用】：
        # 1. reshape: 将最后一维（inner_dim）分成 heads 和 dim_head
        #    [batch, seq_len, inner_dim] -> [batch, seq_len, heads, dim_head]
        # 2. transpose(1, 2): 交换 heads 和 seq_len 维度
        #    [batch, seq_len, heads, dim_head] -> [batch, heads, seq_len, dim_head]
        #
        # 【为什么需要 transpose？】
        # 这样可以让每个头独立处理，便于并行计算
        query = query.reshape(query.size(0), -1, self.heads, self.dim_head).transpose(1, 2)
        key = key.reshape(key.size(0), -1, self.heads, self.dim_head).transpose(1, 2)
        value = value.reshape(value.size(0), -1, self.heads, self.dim_head).transpose(1, 2)

        # ==================== 步骤4：计算注意力权重 ====================
        # 【缩放点积注意力公式】：
        # Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
        #
        # 【缩放因子】：
        # 这里使用 scale = 1 / sqrt(sqrt(dim_head)) 而不是标准的 1 / sqrt(dim_head)
        # 这是为了在 float16 精度下更稳定
        # 例如：dim_head=128 时，scale = 1 / sqrt(sqrt(128)) = 1 / sqrt(11.31) ≈ 0.297
        #
        # 【计算过程】：
        # 1. query * scale: 缩放 Query [batch, heads, num_video_tokens, dim_head]
        # 2. key * scale: 缩放 Key [batch, heads, 32, dim_head]
        # 3. key.transpose(-2, -1): 转置 Key [batch, heads, dim_head, 32]
        # 4. (query * scale) @ (key * scale).transpose(-2, -1):
        #    计算注意力分数 [batch, heads, num_video_tokens, 32]
        #    - 每个元素表示视频 token 中第 i 个位置对 LFE 输出中第 j 个查询向量的注意力分数
        #    - 例如：weight[0, 0, 100, 5] 表示第1个视频 token 对第6个面部特征查询的注意力分数
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (query * scale) @ (key * scale).transpose(-2, -1) #batchsize变成2，不同于MoH，MoH要手动扩展
        
        # ==================== 步骤5：Softmax 归一化 ====================
        # 【Softmax 的作用】：
        # 将注意力分数转换为概率分布，使得：
        # 1. 所有分数都在 [0, 1] 范围内
        # 2. 每一行的分数之和为 1（归一化）
        # 3. 较大的分数会被放大，较小的分数会被抑制
        #
        # 【计算过程】：
        # 1. weight.float(): 转换为 float32 精度（提高数值稳定性）
        # 2. torch.softmax(..., dim=-1): 在最后一个维度（32）上进行 softmax
        #    - 对每一行（每个视频 token）的注意力分数进行归一化
        #    - 确保每个视频 token 对所有32个面部特征查询的注意力权重之和为1
        # 3. .type(weight.dtype): 转换回原始数据类型（保持精度一致性）
        #
        # 【注意力权重矩阵的含义】：
        # weight[batch, head, i, j] 表示：
        # - 第 i 个视频 token 对第 j 个面部特征查询的注意力权重
        # - 例如：如果 weight[0, 0, 100, 5] = 0.3，表示第100个视频 token
        #   对第6个面部特征查询（可能是眼睛相关的）有30%的注意力
        # - 这样，眼睛区域的视频 token 可能会对眼睛相关的查询有更高的注意力权重
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)

        # ==================== 步骤6：加权求和 ====================
        # 【加权求和公式】：
        # output = weight @ value
        #
        # 【计算过程】：
        # - weight: [batch, heads, num_video_tokens, 32] - 注意力权重矩阵
        # - value:  [batch, heads, 32, dim_head] - Value 矩阵（32个面部特征查询）
        # - output: [batch, heads, num_video_tokens, dim_head] - 加权后的输出
        #
        # 【数学含义】：
        # 对于每个视频 token，根据注意力权重对32个面部特征查询进行加权求和
        # output[i] = sum(weight[i, j] * value[j] for j in range(32))
        # 这样每个视频 token 都融合了相关的面部特征信息
        #
        # 【实际效果】：
        # - 眼睛区域的视频 token 会更多地融合眼睛相关的面部特征
        # - 嘴巴区域的视频 token 会更多地融合嘴巴相关的面部特征
        # - 这样生成的人脸在每一帧都保持身份一致性
        out = weight @ value

        # ==================== 步骤7：重塑回原始格式 ====================
        # 【重塑过程】：
        # 1. permute(0, 2, 1, 3): 交换 heads 和 seq_len 维度
        #    [batch, heads, num_video_tokens, dim_head] -> [batch, num_video_tokens, heads, dim_head]
        # 2. reshape(batch_size, seq_len, -1): 将 heads 和 dim_head 合并
        #    [batch, num_video_tokens, heads, dim_head] -> [batch, num_video_tokens, inner_dim]
        #    其中 inner_dim = heads * dim_head = 2048
        #
        # 【最终形状】：
        # out: [batch, num_video_tokens, inner_dim] = [batch, 17550, 2048]
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)

        # ==================== 步骤8：输出投影 ====================
        # 【输出投影的作用】：
        # 1. 将多头注意力的输出投影回视频 token 的维度（3072）
        # 2. 融合不同注意力头的信息
        # 3. 提供额外的非线性变换能力（虽然这里是线性的，但配合残差连接可以实现非线性）
        #
        # 【最终输出】：
        # 返回更新后的视频 token 特征，形状 [batch, num_video_tokens, 3072]
        # 这个输出会通过残差连接与原始 hidden_states 相加（在调用处完成）：
        # hidden_states = hidden_states + self.local_face_scale * output
        # 其中 self.local_face_scale 是一个可学习的缩放因子，控制身份注入的强度
        perceiver_output = self.to_out(out)
        
        return perceiver_output


class ConsisIDBlock(nn.Module):
    r"""
    ConsisID 模型的核心 Transformer 块。
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        time_embed_dim: int,
        dropout: float = 0.0,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = False,
        qk_norm: bool = True,
        norm_elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        final_dropout: bool = True,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
        # 新增：Mona 模块参数
        enable_mona: bool = False,
        sample_height: int = 60,
        sample_width: int = 90,
        patch_size: int = 2,
        # 新增：Differ 模块参数
        enable_Differ: bool = False,
        # 新增：SparseVideoAttention 模块参数
        enable_sparse_video_attn: bool = False,
        sparse_k1: int = 2,
        sparse_k2: int = 3,
    ):
        super().__init__()

        # 保存参数
        self.enable_mona = enable_mona
        self.enable_Differ = enable_Differ
        self.enable_sparse_video_attn = enable_sparse_video_attn
        self.grid_h = sample_height // patch_size
        self.grid_w = sample_width // patch_size

        # ==================== 第1部分：自注意力层 ====================
        # 创建归一化层，CogVideoXLayerNormZero 是一种特殊的归一化层，它会：
        # 1. 对输入进行归一化
        # 2. 根据时间嵌入（temb）生成一个"门控"（gate）参数
        # 3. 这个门控参数会控制注意力输出的强度（类似于 AdaLN）
        self.norm1 = CogVideoXLayerNormZero(time_embed_dim, dim, norm_elementwise_affine, norm_eps, bias=True)

        # ==================== Attention 层的自注意力和交叉注意力统一实现 ====================
        # 【实现原理】（在 CogVideoXAttnProcessor2_0 中）：
        # 步骤1：拼接序列
        #   - 输入：hidden_states (视频 token) + encoder_hidden_states (文本 token)
        #   - 操作：torch.cat([encoder_hidden_states, hidden_states], dim=1)
        #   - 结果：拼接后的序列 [文本token | 视频token]
        #
        # 步骤2：生成 Q、K、V
        #   - 从拼接后的序列中统一生成 Query、Key、Value
        #   - query = attn.to_q(拼接序列)
        #   - key = attn.to_k(拼接序列)
        #   - value = attn.to_v(拼接序列)
        #
        # 步骤3：注意力计算（同时包含自注意力和交叉注意力）
        #   - 当 Query 来自视频 token，Key/Value 也来自视频 token → 自注意力
        #   - 当 Query 来自视频 token，Key/Value 来自文本 token → 交叉注意力
        #   - 当 Query 来自文本 token，Key/Value 来自文本 token → 文本自注意力
        #   - 当 Query 来自文本 token，Key/Value 来自视频 token → 文本对视频的交叉注意力
        #
        # 步骤4：分离输出
        #   - 将注意力输出分离回文本和视频两部分
        #   - encoder_hidden_states, hidden_states = output.split([text_len, video_len])
        #
        # ==================== 注意力机制的核心思想 ====================
        # 1. 文本 token 和视频 token 全部拼接在一起
        # 2. 每一个 token（不管是文本还是视频）都会对剩余其他的所有 token 进行注意力计算
        # 3. 然后根据注意力权重更新自己
        #
        # 【具体实现】：
        # - 每个 token 作为 Query（查询者），想知道"我应该关注谁"
        # - 所有 token（包括文本和视频）作为 Key 和 Value（被查询者）
        # - 通过注意力计算，每个 token 得到对所有 token 的注意力权重
        # - 根据这些权重，对 Value 进行加权求和，得到更新后的特征
        # 【一句话总结】：
        # 所有 token 在一个统一的注意力矩阵中相互关注，每个 token 根据注意力权重融合所有其他 token 的信息来更新自己
        self.attn1 = Attention(
            query_dim=dim,                      # Query 的维度（如 1920）
            dim_head=attention_head_dim,        # 每个注意力头的维度（如 64）
            heads=num_attention_heads,          # 注意力头的数量（如 30）
            qk_norm="layer_norm" if qk_norm else None,  # Query 和 Key 的归一化方式
            eps=1e-6,                           # 归一化的 epsilon（防止除零）
            bias=attention_bias,                # 是否在 Q、K、V 投影层使用偏置
            out_bias=attention_out_bias,        # 输出投影层是否使用偏置
            processor=CogVideoXAttnProcessor2_0(),  # 使用 CogVideoX 的注意力处理器（支持旋转位置编码）
        )

        # ==================== 第2部分：前馈网络 ====================
        # 第二个归一化层，同样会根据时间嵌入生成门控参数
        self.norm2 = CogVideoXLayerNormZero(time_embed_dim, dim, norm_elementwise_affine, norm_eps, bias=True)

        # FeedForward 网络：标准的 MLP（多层感知机）
        # 结构通常是：Linear -> Activation -> Dropout -> Linear
        # 用于对特征进行非线性变换，增加模型的表达能力
        self.ff = FeedForward(
            dim,                    # 输入和输出的维度
            dropout=dropout,        # Dropout 概率
            activation_fn=activation_fn,  # 激活函数（如 GELU）
            final_dropout=final_dropout,  # 最后是否应用 dropout
            inner_dim=ff_inner_dim, # 隐藏层维度（默认是 4 * dim）
            bias=ff_bias,           # 是否使用偏置
        )


        # ==================== 新增：Differ 模块 ====================
        if self.enable_Differ:
            # 实例化 Differ，与 attn1 并联使用
            self.diff_attn = Differ(
                dim=dim,                          # 与 attn1 相同的维度（如 1920）
                num_heads=num_attention_heads,    # 与 attn1 相同的头数（如 30）
                qkv_bias=attention_bias,          # 与 attn1 相同的 bias 设置
                attn_drop=dropout,                # Attention dropout
                proj_drop=dropout,                # 输出投影 dropout
                lambda_init=0.8,                  # λ 初始化为 0.8（论文推荐值）
                slice_size=512                    # 🔧 启用注意力分块（显存优化，512是推荐值）
            )
            # 🔧 关键：门控参数初始化为 0.0，让 Differ 逐渐参与训练
            # 训练初期，Differ 的输出是随机的，门控为 0 可以保护预训练的 attn1
            # 随着训练进行，门控会逐渐增大，让 Differ 发挥作用
            self.diff_attn_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        hidden_states: torch.Tensor,           # 视频 token 的隐藏状态 [batch, num_video_tokens, dim]
        encoder_hidden_states: torch.Tensor,   # 文本 token 的隐藏状态 [batch, num_text_tokens, dim]
        temb: torch.Tensor,                    # 时间嵌入 [batch, time_embed_dim]
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # 旋转位置编码（可选）
        attention_kwargs: Optional[Dict[str, Any]] = None,  # 注意力的额外参数
    ) -> torch.Tensor:
        """
        前向传播方法：执行一次 Transformer 块的计算。
        
        【重要说明：交叉注意力的输入来源】
        
        在这个 ConsisIDBlock 中，交叉注意力的输入是：
        - hidden_states: 视频 token（来自 VAE 编码的视频潜在表示）
        - encoder_hidden_states: 文本 token（来自文本编码器的输出）
        
        【注意】这里的交叉注意力输入不是 LFE 的输出！
        LFE 的输出（valid_face_emb）是通过另一个独立的交叉注意力模块（PerceiverCrossAttention）
        在 Transformer 层之间注入的，而不是作为 ConsisIDBlock 的输入。
        
        流程：
        1. 归一化并生成门控参数（根据时间嵌入）
        2. 自注意力和交叉注意力计算（文本↔视频）
        3. 残差连接（通过门控参数控制）
        4. 再次归一化并生成门控参数
        5. 前馈网络计算
        6. 残差连接（通过门控参数控制）
        
        返回更新后的视频 token 和文本 token 的隐藏状态。
        """
        text_seq_length = encoder_hidden_states.size(1)  # 文本 token 的长度
        attention_kwargs = attention_kwargs or {}

        #第一次归一化
        # 返回：
        # orm_hidden_states：归一化后的视频 token
        # norm_encoder_hidden_states：归一化后的文本 token
        # gate_msa：视频 token 的门控参数，用于控制残差连接的强度（第2347行），根据时间嵌入动态生成
        # enc_gate_msa：文本 token 的门控参数，用于控制残差连接的强度（第2348行），根据时间嵌入动态生成
        norm_hidden_states, norm_encoder_hidden_states, gate_msa, enc_gate_msa = self.norm1(
            hidden_states, encoder_hidden_states, temb
        )

        # Attention实现视频token和文本token的统一注意力计算
        attn_hidden_states, attn_encoder_hidden_states = self.attn1(
            hidden_states=norm_hidden_states,#视频token
            encoder_hidden_states=norm_encoder_hidden_states,#文本token
            image_rotary_emb=image_rotary_emb,#旋转位置编码
            **attention_kwargs,#注意力参数
        )
        
        # ==================== 新增：Differ 并联分支 ====================
        if self.enable_Differ:
            # 🔧 Differ 需要拼接输入（自注意力模式）
            # 拼接顺序：[文本 token, 视频 token]，与 attn1 内部的处理一致
            combined_input = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)
            
            # Differ 前向传播
            diff_attn_output = self.diff_attn(combined_input)
            
            # 分离回文本和视频两部分
            text_len = norm_encoder_hidden_states.shape[1]
            diff_attn_encoder_hidden_states = diff_attn_output[:, :text_len]      # 文本部分
            diff_attn_hidden_states = diff_attn_output[:, text_len:]              # 视频部分
            
            # 🎯 关键：门控融合 attn1 和 Differ 的输出
            # 公式：output = attn1_output + gate * diff_attn_output
            # 门控初始化为 0，训练过程中逐渐增大，让 Differ 逐步发挥作用
            attn_hidden_states = attn_hidden_states + self.diff_attn_gate * diff_attn_hidden_states
            attn_encoder_hidden_states = attn_encoder_hidden_states + self.diff_attn_gate * diff_attn_encoder_hidden_states
        
        
        #残差连接
        hidden_states = hidden_states + gate_msa * attn_hidden_states
        encoder_hidden_states = encoder_hidden_states + enc_gate_msa * attn_encoder_hidden_states

        #再次归一化
        norm_hidden_states, norm_encoder_hidden_states, gate_ff, enc_gate_ff = self.norm2(
            hidden_states, encoder_hidden_states, temb
        )

        #FFN，对特征进行非线性变换和提炼，增加模型的表达能力
        norm_hidden_states = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim=1)
        ff_output = self.ff(norm_hidden_states)

        # 分离 FFN 输出
        ff_output_text = ff_output[:, :text_seq_length]
        ff_output_video = ff_output[:, text_seq_length:]

        # ==================== 第1步：残差连接（与原始特征融合）====================
        # 🔧 关键修改：先完成残差连接，再应用 Mona（串联设计，符合论文）
        hidden_states = hidden_states + gate_ff * ff_output_video  # 视频部分：融合原始特征和 FFN 输出
        encoder_hidden_states = encoder_hidden_states + enc_gate_ff * ff_output_text  # 文本部分


        # ==================== 返回更新后的隐藏状态 ====================
        return hidden_states, encoder_hidden_states


class ConsisIDTransformer3DModel(ModelMixin, ConfigMixin, PeftAdapterMixin, CacheMixin):

    # ==================== 类属性配置 ====================
    _skip_layerwise_casting_patterns = ["patch_embed", "norm"]  # 跳过这些层的类型转换
    _supports_gradient_checkpointing = True  # 支持梯度检查点以节省显存
    _no_split_modules = ["ConsisIDBlock", "CogVideoXPatchEmbed"]  # 这些模块不能被分割到不同设备

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 30,
        attention_head_dim: int = 64,
        in_channels: int = 16,
        out_channels: Optional[int] = 16,
        flip_sin_to_cos: bool = True,
        freq_shift: int = 0,
        time_embed_dim: int = 512,
        ofs_embed_dim: Optional[int] = None,
        text_embed_dim: int = 4096,
        num_layers: int = 30,
        dropout: float = 0.0,
        attention_bias: bool = True,
        sample_width: int = 90,
        sample_height: int = 60,
        sample_frames: int = 49,
        patch_size: int = 2,
        patch_size_t: Optional[int] = None,
        temporal_compression_ratio: int = 4,
        max_text_seq_length: int = 226,
        activation_fn: str = "gelu-approximate",
        timestep_activation_fn: str = "silu",
        norm_elementwise_affine: bool = True,
        norm_eps: float = 1e-5,
        spatial_interpolation_scale: float = 1.875,
        temporal_interpolation_scale: float = 1.0,
        use_rotary_positional_embeddings: bool = False,
        use_learned_positional_embeddings: bool = False,
        patch_bias: bool = True,
        is_train_face: bool = False,
        is_kps: bool = False,
        cross_attn_interval: int = 2,
        cross_attn_dim_head: int = 128,
        cross_attn_num_heads: int = 16,
        # 🔧 新增：Differ 隔层注入参数
        diffattn_interval: int = 2,  # 每隔多少层注入一次 Differ（默认2）
        LFE_id_dim: int = 1280,
        LFE_vit_dim: int = 1024,
        LFE_depth: int = 10,
        LFE_dim_head: int = 64,
        LFE_num_heads: int = 16,
        LFE_num_id_token: int = 5,
        LFE_num_querie: int = 32,
        LFE_output_dim: int = 2048,
        LFE_ff_mult: int = 4,
        LFE_num_scale: int = 5,
        local_face_scale: float = 1.0,
        # 新增：Mona 模块配置
        enable_mona: bool = False,
        # 新增：Differ 模块配置
        enable_Differ: bool = False,
        # 新增：SparseVideoAttention 模块配置
        enable_sparse_video_attn: bool = False,  # 是否启用稀疏视频自注意力
        sparse_interval: int = 2,                # 隔层注入间隔（与 Differ 可以相同或不同）
        sparse_k1: int = 2,                      # 第一路稀疏度（2=保留50%）
        sparse_k2: int = 3,                      # 第二路稀疏度（3=保留33%）
        # 🆕 新增：MoH 模块配置
        enable_moh: bool = False,             # 是否启用 MoH（全局开关）
        moh_interval: int = 0,                # MoH 启用间隔（0=全部启用，1=每隔1个，2=每隔2个）
        moh_num_heads: int = None,           # MoH 的注意力头数（None=使用 cross_attn_num_heads）
        moh_head_dim: int = None,            # MoH 的每个头维度（None=使用 cross_attn_dim_head）
        moh_shared_head: int = None,         # MoH 的共享头数量（None=自动计算 num_heads//2）
        moh_routed_head: int = None,         # MoH 的路由头数量（None=自动计算 num_heads//2）
        # 🔧 新增：SAB 模块配置
        enable_sab: bool = False,             # 是否启用 SAB
        sab_interval: int = 2,                # 隔层注入间隔（与 Perceiver 错开）
        sab_start_layer: int = 1,             # 起始层（默认从 Block 1 开始，与 Perceiver Block 0 错开）
        num_sab_injections: int = None,       # 🔑 SAB 注入次数上限（None=不限制，数字=最多注入N次）
        sab_aggregator_heads: int = 4,        # Query Aggregator 的注意力头数
        sab_groups: int = None,               # SAB groups（默认 None，会自动设为 dim // 32）
        sab_scale: float = 0.0,               # SAB 输出的缩放系数（零初始化）
        enable_face_enhancer: bool = False,   # 🔧 是否启用 Face Enhancer（默认关闭，通过命令行控制）
        # 🆕 新增：cfca (Temporal Autoregressive Module) 配置
        enable_cfca: bool = False,             # 是否启用 cfca 模块（默认关闭）
        cfca_chunk_size: int = 3,              # cfca 的 chunk 大小（每个块的帧数）
        cfca_ar_scale: float = 0.2,            # cfca 的残差系数
        cfca_num_heads: int = 8,               # Trans 的注意力头数
        cfca_ff_dim: int = 2048,               # Trans 的前馈网络维度
        cfca_num_layers: int = 6,              # Trans 的层数
        cfca_patch_h: int = 4,                 # CrossAtt 的 patch 高度
        cfca_patch_w: int = 6,                 # CrossAtt 的 patch 宽度
    ):
        """
        初始化 ConsisID Transformer 3D 模型。
        
        这个初始化方法会构建整个模型的架构，包括：
        1. Patch Embedding 层：将输入的视频潜在表示和文本嵌入转换为序列
        2. 时间嵌入层：处理扩散过程的时间步信息
        3. Transformer 块：核心的时空注意力机制
        4. 输出层：将 Transformer 输出转换回视频潜在表示
        5. 面部身份保持模块（可选）：如果 is_train_face=True，会初始化 LFE 和交叉注意力模块
        """

        super().__init__()
        
        # ==================== 计算内部维度（inner_dim）====================
        # 这是多头注意力机制中的关键计算：
        # - num_attention_heads: 注意力头的数量（默认 30 个）
        # - attention_head_dim: 每个注意力头的特征维度（默认 64 维）
        # - inner_dim: 所有注意力头拼接后的总特征维度
        # 
        # 计算公式：inner_dim = num_attention_heads × attention_head_dim
        # 例如：30 个头 × 64 维/头 = 1920 维
        #
        # 为什么需要这个计算？
        # 在多头注意力中，每个头独立计算注意力，然后将所有头的输出拼接起来
        # 拼接后的总维度就是 inner_dim，这个维度会被用于：
        # 1. Patch Embedding 层的输出维度（embed_dim）
        # 2. Transformer 块中注意力层的输入/输出维度
        # 3. 确保模型各层之间的维度匹配
        inner_dim = num_attention_heads * attention_head_dim

        # 验证位置编码配置的合理性
        if not use_rotary_positional_embeddings and use_learned_positional_embeddings:
            raise ValueError(
                "There are no ConsisID checkpoints available with disable rotary embeddings and learned positional "
                "embeddings. If you're using a custom model and/or believe this should be supported, please open an "
                "issue at https://github.com/huggingface/diffusers/issues."
            )

        # 新增：保存 Mona 配置
        self.enable_mona = enable_mona
        # 新增：保存 Differ 配置
        self.enable_Differ = enable_Differ
        # 新增：保存 Face Enhancer 配置
        self.enable_face_enhancer = enable_face_enhancer

        # ==================== 第1步：Patch Embedding 层 ====================
        # 这个层负责将输入的视频潜在表示（latents）和文本嵌入（text embeddings）转换为序列格式
        # 它会将视频帧切分成多个 patch，并将每个 patch 转换为一个 token
        # 同时还会将文本嵌入和视频 patch 嵌入拼接在一起，形成统一的序列
        self.patch_embed = CogVideoXPatchEmbed(
            patch_size=patch_size,
            patch_size_t=patch_size_t,
            in_channels=in_channels,
            embed_dim=inner_dim,
            text_embed_dim=text_embed_dim,
            bias=patch_bias,
            sample_width=sample_width,
            sample_height=sample_height,
            sample_frames=sample_frames,
            temporal_compression_ratio=temporal_compression_ratio,
            max_text_seq_length=max_text_seq_length,
            spatial_interpolation_scale=spatial_interpolation_scale,
            temporal_interpolation_scale=temporal_interpolation_scale,
            use_positional_embeddings=not use_rotary_positional_embeddings,
            use_learned_positional_embeddings=use_learned_positional_embeddings,
        )
        # ==================== Embedding Dropout 层 ====================
        # Dropout 是一种正则化技术，用于防止模型过拟合
        # 
        # 工作原理：
        # 1. 在训练时：随机将一部分神经元（特征）的输出设置为 0
        #    设置概率由 dropout 参数控制（默认 0.0，即不启用）
        # 2. 在推理时：所有神经元都正常工作，但输出会被缩放（乘以 1-dropout）

        self.embedding_dropout = nn.Dropout(dropout)

        # ==================== 第2步：时间嵌入层 ====================
        # 时间嵌入用于告诉模型当前处于扩散过程的哪个时间步
        # 这对于去噪过程至关重要，因为不同时间步需要不同程度的去噪
        self.time_proj = Timesteps(inner_dim, flip_sin_to_cos, freq_shift)  # 将时间步转换为嵌入向量
        self.time_embedding = TimestepEmbedding(inner_dim, time_embed_dim, timestep_activation_fn)  # 时间嵌入的MLP层

        # OFS (Offset) 嵌入：仅在 CogVideoX 1.5-5B I2V 版本中使用
        # 这是一个额外的位置编码，用于处理图像到视频的转换任务
        self.ofs_proj = None
        self.ofs_embedding = None
        if ofs_embed_dim:
            self.ofs_proj = Timesteps(ofs_embed_dim, flip_sin_to_cos, freq_shift)
            self.ofs_embedding = TimestepEmbedding(
                ofs_embed_dim, ofs_embed_dim, timestep_activation_fn
            )  # 与时间嵌入类似，但专门用于 OFS

        # ==================== 第3步：时空 Transformer 块 ====================
        # 这是模型的核心部分，包含多个 Transformer 层
        # 每一层都会对视频序列进行自注意力和交叉注意力计算
        # 这些块能够同时处理空间（图像内）和时间（帧间）的信息
        #
        # 【ConsisIDBlock 的结构】：
        # 每个 ConsisIDBlock 包含：
        # 1. 自注意力层 (Self-Attention)：让视频 token 之间相互关注
        #    - 空间注意力：同一帧内不同位置的 patch 之间
        #    - 时间注意力：不同帧之间相同位置的 patch 之间
        # 2. 交叉注意力层 (Cross-Attention)：让视频 token 关注文本 token
        #    - 确保生成的内容符合文本描述
        # 3. 前馈网络 (Feed-Forward Network)：非线性变换
        # 4. 层归一化 (Layer Normalization)：稳定训练和推理
        #
        # 每个 ConsisIDBlock 包含：
        # 1. 自注意力层（Self-Attention）：视频 token 之间的相互关注
        # 2. 交叉注意力层（Cross-Attention）：视频 token 关注文本 token
        # 3. 前馈网络（Feed-Forward）：非线性特征变换
        # 4. 层归一化（Layer Normalization）：稳定训练过程
        
        # 🔧 关键优化：隔层注入 Differ（参考 PerceiverCrossAttention 的方式）
        # 不是每一层都注入，而是每隔 diffattn_interval 层注入一次，节省约50%显存
        self.diffattn_interval = diffattn_interval
        
        # 🔧 统计 Differ 启用情况
        #创建一个空列表，用于记录启用 Differ 的层索引。，相当于数组
        # 如果某层启用了 Differ，会将其索引加入该列表：  if enable_diff_this_block:
        # diffattn_blocks.append(i)  记录第 i 层启用了 Differ
        #   logger.info(f"   - 启用的层: {diffattn_blocks}")，输出的是列表中的数字索引
        diffattn_blocks = [] 
        # 用于存储所有 Transformer 块
        self.transformer_blocks = nn.ModuleList()
        # 这里的num_layers是42，不是30，D:\Zotera\project\在FAM模块基础上加模块\EfficientViMBlock加上Mona\ckpts\transformer\config.json有写，
        # 所以会创建42个ConsisIDBlock
        
        # 统计启用的层
        sparse_video_blocks = []  # 新增
        
        for i in range(num_layers):
            # 判断这一层是否启用 Differ
            enable_diff_this_block = (enable_Differ and i % diffattn_interval == 0)
            if enable_diff_this_block:
                diffattn_blocks.append(i)
            
            # 判断这一层是否启用 SparseVideoAttention
            enable_sparse_this_block = (enable_sparse_video_attn and i % sparse_interval == 0)
            if enable_sparse_this_block:
                sparse_video_blocks.append(i)
            
            #ConsisIDBlock、ConsisIDTransformer3DModel两个类在同一个文件 transformer_consisid.py 中
            #同一模块内的类可以直接使用
            #这是 Python 的正常行为，不是特殊用法
            block = ConsisIDBlock(
                dim=inner_dim,                      # 特征维度（如 1920）
                num_attention_heads=num_attention_heads,  # 注意力头数（如 30）
                attention_head_dim=attention_head_dim,     # 每个头的维度（如 64）
                time_embed_dim=time_embed_dim,            # 时间嵌入维度（如 512）
                dropout=dropout,                          # Dropout 概率
                activation_fn=activation_fn,               # 激活函数（如 "gelu-approximate"）
                attention_bias=attention_bias,             # 注意力层是否使用偏置
                norm_elementwise_affine=norm_elementwise_affine,  # 归一化是否使用可学习参数
                norm_eps=norm_eps,                       # 归一化的 epsilon 值
                # 🔧 新增：Mona 模块参数
                enable_mona=enable_mona,              # 是否启用 Mona 模块
                sample_height=sample_height,          # 采样高度（用于计算 grid_h）
                sample_width=sample_width,            # 采样宽度（用于计算 grid_w）
                patch_size=patch_size,                # Patch 大小（用于计算 grid）
                # 🔧 关键优化：Differ 隔层注入
                enable_Differ=enable_diff_this_block,
                # 🔧 新增：SparseVideoAttention 隔层注入
                enable_sparse_video_attn=enable_sparse_this_block,
                sparse_k1=sparse_k1,
                sparse_k2=sparse_k2,
            )
            self.transformer_blocks.append(block) # 将创建好的42个ConsisIDBlock对象添加到transformer_blocks列表中
        
        # 🔧 打印 Differ 启用信息
        if enable_Differ:
            logger.info(f"✅ [Differ] 隔层注入已配置:")
            logger.info(f"   - 间隔: 每 {diffattn_interval} 层注入一次")
            logger.info(f"   - 启用的层: {diffattn_blocks}")
            logger.info(f"   - 总计: {len(diffattn_blocks)}/{num_layers} 层启用 Differ")
        
        # 🔧 打印 SparseVideoAttention 启用信息
        if enable_sparse_video_attn:
            logger.info(f"✅ [SparseVideoAttention] 隔层注入已配置:")
            logger.info(f"   - 间隔: 每 {sparse_interval} 层注入一次")
            logger.info(f"   - 启用的层: {sparse_video_blocks}")
            logger.info(f"   - 总计: {len(sparse_video_blocks)}/{num_layers} 层启用 SparseVideoAttention")
            logger.info(f"   - 稀疏度: k1={sparse_k1} (保留{100/sparse_k1:.0f}%), k2={sparse_k2} (保留{100/sparse_k2:.0f}%)")
        
        # 最终的层归一化，在所有 Transformer 块之后应用
        self.norm_final = nn.LayerNorm(inner_dim, norm_eps, norm_elementwise_affine)

        # ==================== 第4步：输出层 ====================
        # 将 Transformer 的输出转换回视频潜在表示的格式
        # AdaLayerNorm 是一种自适应归一化，会根据时间嵌入调整归一化参数
        self.norm_out = AdaLayerNorm(
            embedding_dim=time_embed_dim,
            output_dim=2 * inner_dim,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            chunk_dim=1,
        )

        # 计算输出维度：需要将每个 patch 转换回原始通道数
        if patch_size_t is None:
            # Version 1.0：只有空间 patch（2D）
            output_dim = patch_size * patch_size * out_channels
        else:
            # Version 1.5：包含时间维度的 patch（3D）
            output_dim = patch_size * patch_size * patch_size_t * out_channels

        # 线性投影层：将 Transformer 的特征维度投影到输出维度
        self.proj_out = nn.Linear(inner_dim, output_dim)

        # ==================== 保存面部相关配置 ====================
        self.is_train_face = is_train_face  # 是否启用面部身份保持模块
        self.is_kps = is_kps  # 是否使用关键点

        # ==================== 第5步：身份保持模块配置 ====================
        # 如果启用了面部训练，需要初始化 Local Facial Extractor (LFE) 和交叉注意力模块
        # 这些模块负责提取和注入人脸特征，确保生成视频中的人脸身份一致性
        if is_train_face:
            # ========== LFE (Local Facial Extractor) 配置 ==========
            # LFE 是一个专门用于提取局部面部特征的模块
            # 它接收来自 InsightFace 的身份向量和 EVA-CLIP 的视觉特征，输出融合后的面部特征
            self.LFE_id_dim = LFE_id_dim  # 身份向量的维度（通常来自 InsightFace）
            self.LFE_vit_dim = LFE_vit_dim  # ViT 特征的维度（通常来自 EVA-CLIP）
            self.LFE_depth = LFE_depth  # LFE 的层数
            self.LFE_dim_head = LFE_dim_head  # LFE 中每个注意力头的维度
            self.LFE_num_heads = LFE_num_heads  # LFE 中注意力头的数量
            self.LFE_num_id_token = LFE_num_id_token  # 身份 token 的数量
            self.LFE_num_querie = LFE_num_querie  # 查询 token 的数量（用于提取高频面部信息）
            self.LFE_output_dim = LFE_output_dim  # LFE 输出的特征维度
            self.LFE_ff_mult = LFE_ff_mult  # 前馈网络的倍数因子
            self.LFE_num_scale = LFE_num_scale  # 多尺度特征的数量
            
            # ========== 交叉注意力配置 ==========
            # 这些交叉注意力层负责将 LFE 提取的面部特征注入到 Transformer 的每一层中
            self.inner_dim = inner_dim  # Transformer 的内部维度
            self.cross_attn_interval = cross_attn_interval  # 每隔多少层插入一个交叉注意力
            self.num_cross_attn = num_layers // cross_attn_interval  # 交叉注意力层的总数
            self.cross_attn_dim_head = cross_attn_dim_head  # 交叉注意力中每个头的维度
            self.cross_attn_num_heads = cross_attn_num_heads  # 交叉注意力中头的数量
            self.cross_attn_kv_dim = int(self.inner_dim / 3 * 2)  # Key-Value 的维度
            self.local_face_scale = local_face_scale  # 面部特征的缩放因子，控制面部特征的影响强度
            
            # ========== SAB 模块配置（如果启用）==========
            # 保存 SAB 相关配置为实例属性，供 _init_face_inputs 使用
            self.enable_sab = enable_sab
            self.sab_interval = sab_interval
            self.sab_start_layer = sab_start_layer
            self.num_sab_injections = num_sab_injections  # 🔑 SAB 注入次数上限
            self.sab_aggregator_heads = sab_aggregator_heads
            self.sab_groups = sab_groups
            self.sab_scale_init = sab_scale  # 初始缩放值
            self.num_layers = num_layers  # 总层数（用于计算 SAB Block 数量）
            
            # ========== 🆕 MoH 模块配置 ==========
            # 保存 MoH 相关配置为实例属性，供 _init_face_inputs 使用
            self.enable_moh = enable_moh
            self.moh_interval = moh_interval  # 🔑 MoH 启用间隔
            
            # 🔑 如果未指定，使用 Perceiver 的配置（默认保持一致）
            self.moh_num_heads = moh_num_heads if moh_num_heads is not None else self.cross_attn_num_heads
            self.moh_head_dim = moh_head_dim if moh_head_dim is not None else self.cross_attn_dim_head
            self.moh_shared_head = moh_shared_head if moh_shared_head is not None else (self.moh_num_heads // 2)
            self.moh_routed_head = moh_routed_head if moh_routed_head is not None else (self.moh_num_heads // 2)
            
            # ========== 初始化面部模块 ==========
            # 调用 _init_face_inputs() 来创建 LFE 和交叉注意力模块
            self._init_face_inputs()

        # 梯度检查点：用于在训练时节省显存（默认关闭）
        self.gradient_checkpointing = False
        
        # ==================== 第6步：cfca (Temporal Autoregressive Module) 配置 ====================
        # cfca 用于增强时序一致性，在 latent 空间对视频帧进行自回归建模
        self.enable_cfca = enable_cfca
        
        if enable_cfca:
            logger.info("🚀 [cfca 初始化] 开始初始化 Temporal Autoregressive Module...")
            
            # ==================== 关键参数验证 ====================
            # ⚠️ C 必须能被 num_heads 整除，否则 SelfAttention 的 reshape 会失败
            if out_channels % cfca_num_heads != 0:
                raise ValueError(
                    f"❌ cfca 参数错误：out_channels ({out_channels}) 必须能被 cfca_num_heads ({cfca_num_heads}) 整除！\n"
                    f"   当前 out_channels // cfca_num_heads = {out_channels / cfca_num_heads:.2f}\n"
                    f"   建议的 cfca_num_heads 值：{[i for i in [1, 2, 4, 8, 16] if out_channels % i == 0]}"
                )
            
            # 验证 sample_height 和 sample_width 能被 patch 大小整除
            if sample_height % cfca_patch_h != 0 or sample_width % cfca_patch_w != 0:
                raise ValueError(
                    f"❌ cfca 参数错误：sample_height ({sample_height}) 和 sample_width ({sample_width}) "
                    f"必须能被 patch 大小 ({cfca_patch_h}, {cfca_patch_w}) 整除！"
                )
            
            # 保存 cfca 配置
            self.cfca_chunk_size = cfca_chunk_size
            self.cfca_ar_scale = cfca_ar_scale
            
            cfca_hidden_dim = sample_height * sample_width
            
            # 初始化 Trans
            self.cfca_auto_regressive_transformer = Trans(
                hidden_dim=cfca_hidden_dim,
                num_heads=cfca_num_heads,
                ff_dim=cfca_ff_dim,
                num_layers=cfca_num_layers,
                max_len=5000
            )
            
            # 初始化 CrossAtt
            # dim 和 kv_dim 都是 C * patch_h * patch_w
            cfca_patch_dim = out_channels * cfca_patch_h * cfca_patch_w
            self.cfca_ar_cross_attention = CrossAtt(
                dim=cfca_patch_dim,
                dim_head=128,
                heads=16,
                kv_dim=cfca_patch_dim,
                patch_h=cfca_patch_h,
                patch_w=cfca_patch_w
            )
            
            logger.info(f"✅ [cfca 初始化] cfca 模块初始化成功")
            logger.info(f"   - Chunk Size: {cfca_chunk_size}")
            logger.info(f"   - AR Scale: {cfca_ar_scale}")
            logger.info(f"   - Hidden Dim (H*W): {cfca_hidden_dim} ({sample_height} * {sample_width})")
            logger.info(f"   - Latent Shape: [B, T, C={out_channels}, H={sample_height}, W={sample_width}]")
            logger.info(f"   - Trans:")
            logger.info(f"     - Input Shape: [B, F, C={out_channels}, HW={cfca_hidden_dim}]")
            logger.info(f"     - Num Heads: {cfca_num_heads}")
            logger.info(f"     - FF Dim: {cfca_ff_dim}")
            logger.info(f"     - Num Layers: {cfca_num_layers}")
            logger.info(f"   - CrossAtt:")
            logger.info(f"     - Patch Size: ({cfca_patch_h}, {cfca_patch_w})")
            logger.info(f"     - Patch Dim: {cfca_patch_dim} (C={out_channels} * {cfca_patch_h} * {cfca_patch_w})")
            logger.info(f"     - Heads: 16, Dim Head: 128")
        else:
            self.cfca_auto_regressive_transformer = None
            self.cfca_ar_cross_attention = None

    def _init_face_inputs(self):
        """
        初始化面部身份保持相关的模块。
        
        这个方法会创建两个关键组件：
        1. LocalFacialExtractor (LFE)：提取和融合面部特征
        2. PerceiverCrossAttention：将面部特征注入到 Transformer 中
        """
        device = self.device
        weight_dtype = self.dtype
        
        # ========== Local Facial Extractor (LFE) ==========
        # 这个模块接收两个输入：
        # - id_cond: 来自 InsightFace 的身份向量（Face ID）
        # - id_vit_hidden: 来自 EVA-CLIP 的多层视觉特征
        # 输出：融合后的面部特征向量，用于指导视频生成
        self.local_facial_extractor = LocalFacialExtractor(
            id_dim=self.LFE_id_dim,
            vit_dim=self.LFE_vit_dim,
            depth=self.LFE_depth,
            dim_head=self.LFE_dim_head,
            heads=self.LFE_num_heads,
            num_id_token=self.LFE_num_id_token,
            num_queries=self.LFE_num_querie,
            output_dim=self.LFE_output_dim,
            ff_mult=self.LFE_ff_mult,
            num_scale=self.LFE_num_scale,
            enable_face_enhancer=self.enable_face_enhancer,  # 🔧 self.enable_face_enhancer整个类的所有方法都可以访问；enable_face_enhancer仅在 __init__ 方法内部有效
        ).to(device, dtype=weight_dtype)
        
        # ========== Perceiver Cross Attention 模块列表 ==========
        # 这些交叉注意力层会定期（根据 cross_attn_interval）将 LFE 提取的面部特征
        # 注入到 Transformer 的隐藏状态中，确保生成的人脸保持身份一致性
        # 数量 = Transformer 层数 / 交叉注意力间隔
        
        # 🔧 统计 MoH 启用情况（参考 Differ 第2661-2704行）
        moh_enabled_indices = []
        
        # 创建 PerceiverCrossAttention 列表（使用 for 循环以支持 MoH 间隔启用）
        self.perceiver_cross_attention = nn.ModuleList()
        
        for i in range(self.num_cross_attn):  # 遍历所有 PCA（通常是21个）
            # 🔑 判断是否启用 MoH
            enable_moh_this_pca = False
            if self.enable_moh:
                if self.moh_interval == 0:
                    # interval=0：全部启用
                    enable_moh_this_pca = True
                else:
                    # interval>0：每隔 N 个启用
                    # 例如：interval=1 时，i=0,2,4,6,... 启用
                    #       interval=2 时，i=0,3,6,9,... 启用
                    enable_moh_this_pca = (i % (self.moh_interval + 1) == 0)
                
                if enable_moh_this_pca:
                    moh_enabled_indices.append(i)
            
            # 创建 PerceiverCrossAttention 实例
            pca = PerceiverCrossAttention(
                dim=self.inner_dim,
                dim_head=self.cross_attn_dim_head,
                heads=self.cross_attn_num_heads,
                kv_dim=self.cross_attn_kv_dim,
                # 🆕 传递 MoH 参数
                enable_moh=enable_moh_this_pca,
                moh_num_heads=self.moh_num_heads,
                moh_head_dim=self.moh_head_dim,
                moh_shared_head=self.moh_shared_head,
                moh_routed_head=self.moh_routed_head,
            ).to(device, dtype=weight_dtype)
            
            self.perceiver_cross_attention.append(pca)
        
        # 🔧 打印 MoH 启用信息（参考 Differ 第2701-2704行）
        if self.enable_moh:
            logger.info(f"✅ [MoH] 已配置:")
            logger.info(f"   - 间隔: moh_interval={self.moh_interval}")
            logger.info(f"   - 启用的 PCA 索引: {moh_enabled_indices}")
            logger.info(f"   - 总计: {len(moh_enabled_indices)}/{self.num_cross_attn}")
            logger.info(f"   - MoH 配置: num_heads={self.moh_num_heads}, head_dim={self.moh_head_dim}, "
                       f"shared={self.moh_shared_head}, routed={self.moh_routed_head}")
        
        # ========== SAB 模块列表（如果启用）==========
        # SAB 模块会与 Perceiver 交替注入，提供额外的面部风格特征注入
        if self.enable_sab:
            # 计算 SAB groups（默认为 dim // 32）
            sab_groups_val = self.sab_groups if self.sab_groups is not None else (self.inner_dim // 32)
            
            # 🔧 智能计算 SAB Block 数量（考虑 Perceiver 避让 + 数量限制）
            # 模拟完整的注入过程，计算实际需要多少个 SAB Block
            num_sab_blocks = 0
            next_sab = self.sab_start_layer
            
            # 如果起始层有 Perceiver 冲突，先避让
            if next_sab % self.cross_attn_interval == 0:
                next_sab += 1
            
            # 模拟注入过程
            while next_sab < self.num_layers:
                # 可以注入 SAB
                num_sab_blocks += 1
                
                # 🔑 检查是否达到用户指定的上限
                if self.num_sab_injections is not None and num_sab_blocks >= self.num_sab_injections:
                    logger.info(f"🔧 [SAB限制] 达到用户指定的上限 {self.num_sab_injections} 次，停止计算更多 SAB Block")
                    break
                
                # 计算下一个 SAB 注入点（避让 Perceiver）
                next_candidate = next_sab + self.sab_interval
                
                # 避让下一个候选层的 Perceiver
                while next_candidate % self.cross_attn_interval == 0 and next_candidate < self.num_layers:
                    next_candidate += 1
                
                next_sab = next_candidate
            
            self.sab_blocks = nn.ModuleList(
                [
                    ConsisIDSABBlock(
                        dim=self.inner_dim,
                        face_feature_dim=self.LFE_output_dim,
                        aggregator_heads=self.sab_aggregator_heads,
                        sab_groups=sab_groups_val,
                    ).to(device, dtype=weight_dtype)
                    for _ in range(num_sab_blocks)
                ]
            )
            
            # 注意：sab_interval, sab_start_layer 已经在 __init__ 中保存为实例属性
            # 这里不需要重复保存，但需要保存 sab_scale（门控参数）
            self.sab_scale = self.sab_scale_init
            
            logger.info(f"✅ [SAB 初始化] 已创建 {num_sab_blocks} 个 SAB Block")
            logger.info(f"   - SAB Interval: {self.sab_interval}")
            logger.info(f"   - SAB Start Layer: {self.sab_start_layer}")
            logger.info(f"   - SAB 注入次数限制: {self.num_sab_injections if self.num_sab_injections is not None else '无限制'}")
            logger.info(f"   - SAB Groups: {sab_groups_val}")
            logger.info(f"   - SAB Scale: {self.sab_scale}")
            
            # 🔍 [调试] 显示完整的注入计划（Perceiver vs SAB）
            logger.info(f"   - 注入计划预览（前20层）:")
            next_sab_preview = self.sab_start_layer
            if next_sab_preview % self.cross_attn_interval == 0:
                next_sab_preview += 1
            
            sab_count_preview = 0  # 用于计数 SAB 注入次数
            
            for layer_idx in range(min(20, self.num_layers)):
                has_perceiver = (layer_idx % self.cross_attn_interval == 0)
                has_sab = False
                
                # 🔑 检查是否应该注入 SAB（考虑数量限制）
                if layer_idx == next_sab_preview:
                    if self.num_sab_injections is None or sab_count_preview < self.num_sab_injections:
                        has_sab = True
                        sab_count_preview += 1
                
                status = []
                if has_perceiver:
                    status.append("Perceiver")
                if has_sab:
                    status.append(f"SAB (第{sab_count_preview}次)")
                    # 计算下一个 SAB 注入点
                    next_candidate = layer_idx + self.sab_interval
                    while next_candidate % self.cross_attn_interval == 0 and next_candidate < self.num_layers:
                        next_candidate += 1
                    next_sab_preview = next_candidate
                
                if status:
                    logger.info(f"     Block {layer_idx:2d}: {' + '.join(status)}")
            
            # 显示是否还有更多 SAB
            if self.num_sab_injections is not None and sab_count_preview < num_sab_blocks:
                logger.info(f"     ... (Block 20+ 还有 {num_sab_blocks - sab_count_preview} 次 SAB 注入)")
        
        else:
            self.sab_blocks = None

    def save_face_modules(self, path: str):
        save_dict = {
            "local_facial_extractor": self.local_facial_extractor.state_dict(),
            "perceiver_cross_attention": [ca.state_dict() for ca in self.perceiver_cross_attention],
        }
        torch.save(save_dict, path)

    def load_face_modules(self, path: str):
        """
        从文件加载面部相关模块的权重
        是 train.py 中 LoRA 训练模式的专用函数，目前在 train_face_enhancer.py 中未使用。
        
        【作用】：
        从保存的文件中加载面部相关模块的权重，恢复模型的面部特征提取和注入能力。
        
        【加载的模块】：
        1. local_facial_extractor: 加载 LocalFacialExtractor 的权重
        2. perceiver_cross_attention: 加载所有 PerceiverCrossAttention 的权重
           - 使用 zip 函数将模块和对应的权重字典配对
           - 逐个加载每个 PerceiverCrossAttention 模块的权重
        
        【使用场景】：
        1. 加载预训练的面部相关模块权重
        2. 恢复之前训练的面部模块状态
        3. 从其他模型迁移面部相关模块
        
        Args:
            path: 加载路径（文件路径，例如 "face_modules.pth"）
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.local_facial_extractor.load_state_dict(checkpoint["local_facial_extractor"])
        for ca, state_dict in zip(self.perceiver_cross_attention, checkpoint["perceiver_cross_attention"]):
            ca.load_state_dict(state_dict)

    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        """
        获取模型中所有注意力处理器的字典
        
        【作用】：
        递归遍历模型的所有子模块，找到所有具有 `get_processor` 方法的模块（通常是 Attention 层），
        并收集它们的注意力处理器（AttentionProcessor）。
        
        【返回值】：
        一个字典，键是模块的路径（例如 "transformer_blocks.0.attn1.processor"），
        值是对应的注意力处理器实例。
        
        【使用场景】：
        1. 查看模型使用了哪些注意力处理器
        2. 在设置新的注意力处理器之前，检查处理器的数量和路径
        3. 调试和可视化注意力机制
        
        【递归遍历原理】：
        1. 从顶层模块开始（self.named_children()）
        2. 对每个模块：
           - 如果模块有 `get_processor` 方法，则获取其处理器并添加到字典中
           - 递归遍历该模块的所有子模块
        3. 使用模块的路径作为字典的键，确保每个处理器都有唯一的标识
        
        【示例】：
        假设模型结构如下：
        - transformer_blocks[0].attn1 (有 get_processor 方法)
        - transformer_blocks[1].attn1 (有 get_processor 方法)
        
        返回的字典可能是：
        {
            "transformer_blocks.0.attn1.processor": <CogVideoXAttnProcessor2_0实例>,
            "transformer_blocks.1.attn1.processor": <CogVideoXAttnProcessor2_0实例>,
            ...
        }
        
        Returns:
            Dict[str, AttentionProcessor]: 包含所有注意力处理器的字典，键是模块路径，值是处理器实例
        """
        # ==================== 初始化处理器字典 ====================
        processors = {}

        # ==================== 递归函数：添加处理器 ====================
        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors: Dict[str, AttentionProcessor]):
            """
            递归函数：遍历模块树，收集所有注意力处理器
            
            Args:
                name: 当前模块的路径（例如 "transformer_blocks.0"）
                module: 当前模块实例
                processors: 用于存储处理器的字典（会被修改）
            
            【工作流程】：
            1. 检查当前模块是否有 `get_processor` 方法
               - 如果有，说明这是一个 Attention 层，获取其处理器并添加到字典中
               - 键的格式："{name}.processor"（例如 "transformer_blocks.0.attn1.processor"）
            
            2. 递归遍历当前模块的所有子模块
               - 使用 `module.named_children()` 获取所有子模块
               - 对每个子模块，递归调用此函数
               - 子模块的路径格式："{name}.{sub_name}"（例如 "transformer_blocks.0.attn1"）
            
            3. 返回更新后的 processors 字典
            """
            # 检查当前模块是否有 get_processor 方法（通常是 Attention 层）
            if hasattr(module, "get_processor"):
                # 获取该模块的注意力处理器，并添加到字典中
                # 键的格式："{name}.processor"
                processors[f"{name}.processor"] = module.get_processor()

            # 递归遍历当前模块的所有子模块
            for sub_name, child in module.named_children():
                # 递归调用，子模块的路径是 "{name}.{sub_name}"
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        # ==================== 从顶层模块开始遍历 ====================
        # 遍历模型的所有顶层子模块（例如 transformer_blocks, local_facial_extractor 等）
        for name, module in self.named_children():
            # 对每个顶层模块，递归收集其内部的注意力处理器
            fn_recursive_add_processors(name, module, processors)

        return processors

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attn_processor
    def set_attn_processor(self, processor: Union[AttentionProcessor, Dict[str, AttentionProcessor]]):
        """
        设置模型中所有注意力层的处理器
        
        【作用】：
        递归遍历模型的所有子模块，找到所有具有 `set_processor` 方法的模块（通常是 Attention 层），
        并为它们设置新的注意力处理器。
        
        【参数类型】：
        1. 单个 AttentionProcessor 实例：
           - 所有注意力层都使用同一个处理器
           - 适用于简单的场景，例如统一替换所有注意力处理器
        
        2. 字典（Dict[str, AttentionProcessor]）：
           - 键是模块路径（例如 "transformer_blocks.0.attn1.processor"）
           - 值是对应的处理器实例
           - 可以为不同的注意力层设置不同的处理器
           - 推荐用于可训练的注意力处理器（如 LoRA）
        
        【使用场景】：
        1. 替换注意力机制：例如从标准注意力切换到 LoRA 注意力
        2. 微调特定层：为不同的注意力层设置不同的处理器
        3. 启用/禁用某些注意力功能：通过设置不同的处理器实现
        
        【验证机制】：
        如果传入的是字典，会检查字典的长度是否与模型中注意力层的数量匹配。
        如果不匹配，会抛出 ValueError 异常，防止设置错误。
        
        Parameters:
            processor: 注意力处理器实例或字典
                - 如果是单个 AttentionProcessor：所有注意力层都使用此处理器
                - 如果是字典：键是模块路径，值是对应的处理器实例
        
        Raises:
            ValueError: 如果传入的字典长度与注意力层数量不匹配
        """
        # ==================== 验证处理器数量 ====================
        # 获取模型中所有注意力处理器的数量
        count = len(self.attn_processors.keys())

        # 如果传入的是字典，检查其长度是否与注意力层数量匹配
        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        # ==================== 递归函数：设置处理器 ====================
        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            """
            递归函数：遍历模块树，设置所有注意力处理器
            
            Args:
                name: 当前模块的路径（例如 "transformer_blocks.0"）
                module: 当前模块实例
                processor: 要设置的处理器（单个实例或字典）
            
            【工作流程】：
            1. 检查当前模块是否有 `set_processor` 方法
               - 如果有，说明这是一个 Attention 层，需要设置其处理器
               - 如果 processor 是字典：
                 * 使用 `processor.pop(f"{name}.processor")` 获取并移除对应的处理器
                 * 这样可以确保每个处理器只被使用一次
               - 如果 processor 是单个实例：
                 * 直接使用该实例设置所有注意力层
            
            2. 递归遍历当前模块的所有子模块
               - 使用 `module.named_children()` 获取所有子模块
               - 对每个子模块，递归调用此函数
               - 子模块的路径格式："{name}.{sub_name}"
            """
            # 检查当前模块是否有 set_processor 方法（通常是 Attention 层）
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    # 如果 processor 是单个实例，直接设置
                    # 所有注意力层都使用同一个处理器
                    module.set_processor(processor)
                else:
                    # 如果 processor 是字典，使用对应的处理器
                    # pop 方法会获取并移除字典中的项，确保每个处理器只被使用一次
                    # 键的格式："{name}.processor"（例如 "transformer_blocks.0.attn1.processor"）
                    module.set_processor(processor.pop(f"{name}.processor"))

            # 递归遍历当前模块的所有子模块
            for sub_name, child in module.named_children():
                # 递归调用，子模块的路径是 "{name}.{sub_name}"
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        # ==================== 从顶层模块开始遍历 ====================
        # 遍历模型的所有顶层子模块（例如 transformer_blocks, local_facial_extractor 等）
        for name, module in self.named_children():
            # 对每个顶层模块，递归设置其内部的注意力处理器
            fn_recursive_attn_processor(name, module, processor)


    def forward(
        self,
        hidden_states: torch.Tensor,  # 输入的视频潜在表示 [batch, frames, channels, height, width]
        encoder_hidden_states: torch.Tensor,  # 文本编码器的输出 [batch, seq_len, text_embed_dim]
        timestep: Union[int, float, torch.LongTensor],  # 当前扩散过程的时间步
        timestep_cond: Optional[torch.Tensor] = None,  # 时间步的条件信息（可选）
        ofs: Optional[Union[int, float, torch.LongTensor]] = None,  # OFS 偏移量（仅用于 I2V）
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # 旋转位置编码（可选）
        attention_kwargs: Optional[Dict[str, Any]] = None,  # 注意力机制的额外参数
        id_cond: Optional[torch.Tensor] = None,  # 来自 InsightFace 的身份向量 [batch, id_dim]
        id_vit_hidden: Optional[torch.Tensor] = None,  # 来自 EVA-CLIP 的多层视觉特征（列表）
        return_dict: bool = True,  # 是否返回字典格式的输出
    ):
        """
        前向传播方法：执行一次去噪步骤。
        
        流程：
        1. 处理 LoRA 缩放（如果使用）
        2. 提取面部特征（如果启用 is_train_face）
        3. 生成时间嵌入
        4. Patch Embedding：将视频和文本转换为序列
        5. 通过多个 Transformer 块进行特征提取
        6. 在 Transformer 块之间注入面部特征（如果启用）
        7. 输出层：将特征转换回视频潜在表示
        """
        # ==================== 处理 LoRA 缩放 ====================
        # 如果使用了 LoRA 微调，需要设置缩放因子
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)  # 提取 LoRA 缩放因子
        else:
            lora_scale = 1.0  # 默认不使用缩放

        if USE_PEFT_BACKEND:
            # 如果使用 PEFT 后端，为所有 LoRA 层设置缩放因子
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        # ==================== 提取和融合面部特征 ====================
        # 如果启用了面部身份保持，需要从输入中提取面部特征
        valid_face_emb = None
        if self.is_train_face:
            # 将面部特征移动到正确的设备和数据类型
            id_cond = id_cond.to(device=hidden_states.device, dtype=hidden_states.dtype)
            id_vit_hidden = [
                tensor.to(device=hidden_states.device, dtype=hidden_states.dtype) for tensor in id_vit_hidden
            ]
            # 使用 LFE 提取融合后的面部特征
            # 输入：id_cond [batch, 1280] (InsightFace 身份向量)
            #       id_vit_hidden: 5层 EVA-CLIP 特征，每层 [batch, 577, 1024]
            # 输出：valid_face_emb [batch, 32, 2048] (融合后的面部特征)
            valid_face_emb = self.local_facial_extractor(
                id_cond, id_vit_hidden
            )

        batch_size, num_frames, channels, height, width = hidden_states.shape

        # ==================== 第1步：生成时间嵌入 ====================
        # 时间嵌入告诉模型当前处于扩散过程的哪个时间步
        # 这对于去噪过程至关重要：早期时间步需要大幅去噪，后期只需要微调
        timesteps = timestep
        t_emb = self.time_proj(timesteps)  # 将时间步转换为嵌入向量

        # 确保时间嵌入的数据类型与隐藏状态一致（可能从 float32 转换为 float16/bfloat16）
        t_emb = t_emb.to(dtype=hidden_states.dtype)
        emb = self.time_embedding(t_emb, timestep_cond)  # 通过 MLP 生成最终的时间嵌入

        # 如果使用了 OFS 嵌入（仅用于 I2V 任务），将其添加到时间嵌入中
        if self.ofs_embedding is not None:
            ofs_emb = self.ofs_proj(ofs)
            ofs_emb = ofs_emb.to(dtype=hidden_states.dtype)
            ofs_emb = self.ofs_embedding(ofs_emb)
            emb = emb + ofs_emb  # 将 OFS 嵌入添加到时间嵌入中

        # ==================== 第2步：Patch Embedding ====================
        # 将文本嵌入和视频潜在表示转换为统一的序列格式
        # 输入：encoder_hidden_states [batch, 226, 4096] (文本嵌入)
        #       hidden_states [batch, 13, 32, 60, 90] (视频潜在表示)
        # 输出：拼接后的序列 [batch, 17776, 3072]
        #       其中前 226 个 token 是文本，后面 17550 个 token 是视频 patch
        hidden_states = self.patch_embed(encoder_hidden_states, hidden_states)
        hidden_states = self.embedding_dropout(hidden_states)  # 应用 dropout

        # 分离文本和视频 token
        text_seq_length = encoder_hidden_states.shape[1]
        encoder_hidden_states = hidden_states[:, :text_seq_length]  # 文本 token [batch, 226, 3072]
        hidden_states = hidden_states[:, text_seq_length:]  # 视频 token [batch, 17550, 3072]

        # ==================== 第3步：通过 Transformer 块 ====================
        # 这是模型的核心计算部分，每一层都会：
        # 1. 对视频 token 进行自注意力（空间和时间）
        #    视频 token 之间相互关注，学习空间布局和时间序列关系
        # 2. 对视频 token 进行交叉注意力（让视频关注文本描述）
        #    视频 token 作为 Query，文本 token 作为 Key/Value
        #    这样视频生成过程会关注文本描述，确保生成的内容符合文本提示
        # 3. 如果启用了面部模块，定期注入面部特征
        #    通过 PerceiverCrossAttention 将 LFE 提取的面部特征注入到视频 token 中
        ca_idx = 0  # Perceiver Cross Attention 的索引

        #=================== SAB 注入 ====================
        sab_idx = 0  # SAB 的索引
        
        # 🔧 SAB 智能避让：初始化下一个 SAB 注入点（每次 forward 都重新计算）
        # 如果起始层本身就有 Perceiver，需要先避让
        if hasattr(self, 'sab_blocks') and self.sab_blocks is not None:
            next_sab_layer = self.sab_start_layer
            # 检查起始层是否有 Perceiver 冲突
            if next_sab_layer % self.cross_attn_interval == 0:
                logger.info(f"🔧 [SAB避让] 起始层 Block {next_sab_layer+1} 有Perceiver冲突，调整到 Block {next_sab_layer+2}")
                next_sab_layer += 1
        else:
            next_sab_layer = -1  # 不启用 SAB
        
        # 🔧 计算空间元数据（用于 SAB 的 reshape 操作）
        # hidden_states: [B, Seq_Len, C]
        # Seq_Len = num_frames * height * width (在 patch 空间)
        latent_height = height // self.config.patch_size
        latent_width = width // self.config.patch_size
        
        # 🔧 从序列长度推导实际帧数（更安全的方式）
        # 在 I2V 模式下，输入可能被拼接，导致帧数翻倍
        B_seq, Seq_Len, C_seq = hidden_states.shape
        actual_num_frames = Seq_Len // (latent_height * latent_width)
        
        if actual_num_frames != num_frames:
            logger.info(f"🔍 [SAB] 检测到帧数变化: 原始={num_frames}, 实际={actual_num_frames} (可能是 I2V 拼接导致)")
            num_frames = actual_num_frames  # 使用实际帧数

        #=================== SAB 注入 ====================

        #依次取出第 i 层 Transformer 模块 block，让我既能运行这一层的计算，又能利用层号 i 来判断是否需要在这里插入额外的人脸控制信号
        for i, block in enumerate(self.transformer_blocks): #self.transformer_blocks: 这是一个包含所有 Transformer 层的列表（类型为 nn.ModuleList）。
            # 🔍 [调试] 打印 Block 处理进度
            if self.is_train_face and (i == 0 or (i + 1) % 10 == 0 or i == len(self.transformer_blocks) - 1):
                logger.info(f"🔄 [DiT] 正在经过 Block {i + 1}/{len(self.transformer_blocks)}")
                # 🔍 [新增] 打印文本和视频 Token 的形状 (仅在第一个 Block)
                if i == 0:
                     logger.info(f"   - 视频 Token (Query/Target): {hidden_states.shape} (由32ch Latent编码而来)")
                     logger.info(f"   - 文本 Token (Context):      {encoder_hidden_states.shape} (参与 Cross-Attention)")
                     logger.info("👉 [Attention 1] 即将执行 Block 内部的 文本-视频 Joint Attention (Concat + Self-Attn)")
                
                # 🔍 [显存监控] 每10个 Block 显示显存状态
                if torch.cuda.is_available() and (i + 1) % 10 == 0:
                    mem_allocated = torch.cuda.memory_allocated() / 1024**3
                    mem_reserved = torch.cuda.memory_reserved() / 1024**3
                    logger.info(f"   📊 [显存] Block {i + 1}: 已分配={mem_allocated:.2f}GB, 已保留={mem_reserved:.2f}GB")

            #正在计算梯度+模型启用了梯度检查点，那就用一种‘算两遍’的特殊方式来运行这一层 Block，防止显存爆掉
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states, encoder_hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    emb,
                    image_rotary_emb,
                    attention_kwargs,
                )
                #直接调用block 的 forward 方法
                #输入：hidden_states（视频 token）、encoder_hidden_states（文本 token）
                #输出：更新后的 hidden_states、encoder_hidden_states
            else:
                hidden_states, encoder_hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=emb,
                    image_rotary_emb=image_rotary_emb,
                    attention_kwargs=attention_kwargs,
                )#如果现在不是在训练，或者没有开启省显存模式，那就正常运行这一层 Block，计算量会稍微大一点，但更稳定

            # ========== 注入面部特征（如果启用） ==========
            # 【数据流】：
            # 1. LFE 提取面部特征：id_cond + id_vit_hidden → valid_face_emb [batch, 32, 2048]
            # 2. PerceiverCrossAttention 将面部特征注入视频：
            #    - valid_face_emb 作为 Key/Value
            #    - hidden_states（视频 token）作为 Query
            # 3. 输出被缩放后添加到 hidden_states 中，实现身份注入
            if self.is_train_face:
                if i % self.cross_attn_interval == 0 and valid_face_emb is not None: #每隔cross_attn_interval=2个Block就注入一次面部特征
                    # 🔍 [调试] 确认注入点
                    if i < 10: # 前几次注入打印一下
                        logger.info(f"💉 [DiT] 在 Block {i+1} 后注入面部特征")
                        logger.info("👉 [Attention 2] 正在执行 面部特征注入 (Perceiver Cross-Attention)")

                    # 使用交叉注意力self.perceiver_cross_attention[ca_idx]将面部特征注入到视频特征中
                    # valid_face_emb [batch, 32, 2048] 作为 Key/Value（LFE 的输出）
                    # hidden_states [batch, 17550, 3072] 作为 Query（视频 token）
                    # 输出会被缩放并添加到原始 hidden_states 中
                    #self.perceiver_cross_attention[ca_idx]，perceiver_cross_attention：一个 ModuleList，包含多个 PerceiverCrossAttention 模块
                    #ca_idx：当前使用的交叉注意力模块索引（每隔 cross_attn_interval=2 个 Block 使用一次）
                    #self.local_face_scale，作用：控制面部特征注入的强度，默认值为1.0，可通过 config.json 中的 local_face_scale 参数调整
                    #也可以通过在 train_face_enhancer.py 的 transformer_kwargs 中添加 'local_face_scale': 2 来改变面部特征注入的强度。
                    hidden_states = hidden_states + self.local_face_scale * self.perceiver_cross_attention[ca_idx](
                        valid_face_emb, hidden_states
                    )
                    ca_idx += 1#隔一个Block就注入一次面部特征
                
                # ========== SAB 注入（智能避让 Perceiver + 数量控制）==========
                # SAB 通过 2D 空间操作注入风格化的面部特征
                # 🔧 策略：
                # 1. 与 Perceiver 交替注入（避让冲突）
                # 2. 达到用户指定的注入次数后停止
                elif hasattr(self, 'sab_blocks') and self.sab_blocks is not None and valid_face_emb is not None:
                    # 🔑 检查是否到达了计划的 SAB 注入点 且 未超过数量限制
                    if i == next_sab_layer and sab_idx < len(self.sab_blocks):
                        # 🔍 [调试] 确认 SAB 注入点（显示当前是第几次注入）
                        if i < 10 or sab_idx < 5:
                            logger.info(f"🎨 [DiT] 在 Block {i+1} 后注入 SAB 风格特征 (第{sab_idx+1}/{len(self.sab_blocks)}次)")
                            logger.info("👉 [Attention 3] 正在执行 SAB 风格注入 (Query Aggregation + 2D SAB)")
                        
                        # 使用 SAB 将面部风格特征注入到视频特征中
                        # valid_face_emb [batch, 32, 2048] -> Query Agg -> [batch, 2048]
                        # hidden_states [batch, Seq_Len, C] -> Reshape -> [B*F, C, H, W] -> SAB -> Reshape -> [batch, Seq_Len, C]
                        
                        # 🔍 [调试] 显存监控
                        if torch.cuda.is_available() and i < 5:
                            mem_allocated = torch.cuda.memory_allocated() / 1024**3
                            mem_reserved = torch.cuda.memory_reserved() / 1024**3
                            logger.info(f"   📊 [显存] Block {i+1} SAB前: 已分配={mem_allocated:.2f}GB, 已保留={mem_reserved:.2f}GB")
                        
                        hidden_states = self.sab_blocks[sab_idx](
                            hidden_states,
                            valid_face_emb,
                            num_frames=num_frames,
                            height=latent_height,
                            width=latent_width
                        )
                        
                        # 🔍 [调试] SAB 后的显存
                        if torch.cuda.is_available() and i < 5:
                            mem_allocated = torch.cuda.memory_allocated() / 1024**3
                            mem_reserved = torch.cuda.memory_reserved() / 1024**3
                            logger.info(f"   📊 [显存] Block {i+1} SAB后: 已分配={mem_allocated:.2f}GB, 已保留={mem_reserved:.2f}GB")
                        
                        sab_idx += 1
                        
                        # 🔧 计算下一个 SAB 注入点（避让 Perceiver）
                        next_candidate = i + self.sab_interval
                        # 如果下一个候选层有 Perceiver 冲突，延迟一层
                        while next_candidate % self.cross_attn_interval == 0 and next_candidate < len(self.transformer_blocks):
                            logger.info(f"   ⚠️ [SAB避让] Block {next_candidate+1} 有Perceiver冲突，延迟到 Block {next_candidate+2}")
                            next_candidate += 1
                        next_sab_layer = next_candidate
            
            # 🔧 [显存优化] 在关键节点主动清理显存缓存
            # 每10个 Block 后清理一次，帮助 PyTorch 回收不用的显存
            if torch.cuda.is_available() and (i + 1) % 10 == 0:
                torch.cuda.empty_cache()

        # 最终的层归一化
        hidden_states = self.norm_final(hidden_states)

        # ==================== 第4步：输出层 ====================
        # 将 Transformer 的输出转换回视频潜在表示的格式
        hidden_states = self.norm_out(hidden_states, temb=emb)  # 自适应归一化（根据时间嵌入调整）
        hidden_states = self.proj_out(hidden_states)  # 线性投影到输出维度

        # ==================== 第5步：Unpatchify（将 patch 转换回视频格式） ====================
        # 将序列格式的 patch token 重新组织成视频潜在表示的格式
        p = self.config.patch_size  # 空间 patch 大小（通常是 2）
        p_t = self.config.patch_size_t  # 时间 patch 大小（Version 1.5 才有）

        if p_t is None:
            # Version 1.0：只有空间 patch（2D）
            # 将 [batch, num_patches, patch_dim] 重塑为 [batch, frames, height, width, channels]
            output = hidden_states.reshape(batch_size, num_frames, height // p, width // p, -1, p, p)
            output = output.permute(0, 1, 4, 2, 5, 3, 6).flatten(5, 6).flatten(3, 4)
        else:
            # Version 1.5：包含时间维度的 patch（3D）
            # 需要处理时间维度的 patch
            output = hidden_states.reshape(
                batch_size, (num_frames + p_t - 1) // p_t, height // p, width // p, -1, p_t, p, p
            )
            output = output.permute(0, 1, 5, 4, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(1, 2)

        # ==================== 第6步：cfca (Temporal Autoregressive Module) 处理 ====================
        # 在 latent 空间进行时序自回归建模，增强帧间一致性
        if self.enable_cfca and self.cfca_auto_regressive_transformer is not None:
            # 🔧 只在第一个 batch 打印详细信息，避免日志爆炸
            debug_cfca = not hasattr(self, '_cfca_debug_printed')
            if debug_cfca:
                logger.info("🎬 [cfca] 开始时序自回归处理...")
                self._cfca_debug_printed = True
            
            # output shape: [B, T, C, H, W]
            # 例如: [1, 13, 16, 60, 90]
            B, T, C, H, W = output.shape
            
            # 保存原始输出用于残差连接
            output_original = output
            
            # 分离第一帧作为条件
            first_frame = output[:, :1, :, :, :]  # [B, 1, C, H, W]
            remaining_frames = output[:, 1:, :, :, :]  # [B, T-1, C, H, W]
            
            # 按 chunk_size 切分剩余帧
            chunks = torch.split(remaining_frames, self.cfca_chunk_size, dim=1)
            
            processed_chunks = []
            processed_chunks.append(first_frame.view(B, 1, C, H * W))  # 第一帧直接保存
            
            prev_hidden_state = None  # 用于存储上一个 chunk 的最后一帧
            
            # 逐个处理每个 chunk
            for chunk_idx, chunk_5d in enumerate(chunks):
                # chunk_5d: [B, chunk_size, C, H, W]
                chunk_len = chunk_5d.size(1)
                
                # (1) 确定条件帧
                if chunk_idx == 0:
                    # 第一个 chunk 使用 first_frame
                    cond_frame_4d = first_frame.view(B, 1, C, H * W)
                else:
                    # 后续 chunk 使用上一个 chunk 的最后一帧
                    cond_frame_4d = prev_hidden_state
                
                # (2) 展平当前 chunk: [B, chunk_size, C, H*W]
                chunk_4d = chunk_5d.view(B, chunk_len, C, H * W)
                
                # (3) 拼接条件帧: [B, chunk_size+1, C, H*W]
                chunk_4d = torch.cat([cond_frame_4d, chunk_4d], dim=1)
                cur_chunk_len = chunk_4d.size(1)  # = chunk_size + 1
                
                # (4) 构建因果 msk
                causal_msk = torch.triu(
                    torch.ones(cur_chunk_len, cur_chunk_len, device=chunk_4d.device),
                    diagonal=1
                ).bool()
                
                # (5) 自回归 Transformer
                processed_chunk_4d = self.cfca_auto_regressive_transformer(chunk_4d, causal_msk=causal_msk)
                # processed_chunk_4d: [B, chunk_size+1, C, H*W]
                
                # (6) 去掉条件帧
                processed_chunk_4d = processed_chunk_4d[:, 1:, :, :]  # [B, chunk_size, C, H*W]
                processed_chunk_5d = processed_chunk_4d.view(B, -1, C, H, W)  # [B, chunk_size, C, H, W]
                
                # (7) Cross Attention with 原始帧
                # 计算当前 chunk 在原视频中的起止索引
                start_idx = chunk_idx * self.cfca_chunk_size + 1  # +1 因为第一帧被分离
                end_idx = start_idx + processed_chunk_5d.size(1)
                
                # Key/Value 来自原始帧
                context_5d = output_original[:, start_idx:end_idx, :, :, :]  # [B, chunk_size, C, H, W]
                
                # CrossAtt: x (Key/Value), latents (Query)
                cross_out_5d = self.cfca_ar_cross_attention(context_5d, processed_chunk_5d)
                
                # (8) 残差连接（chunk 级别）
                final_chunk_5d = processed_chunk_5d + self.cfca_ar_scale * cross_out_5d
                
                # (9) 更新 prev_hidden_state
                prev_hidden_state = final_chunk_5d[:, -1:, :, :, :].view(B, 1, C, H * W)
                
                # (10) 收集处理后的 chunk
                processed_chunks.append(final_chunk_5d.view(B, final_chunk_5d.size(1), C, H * W))
            
            # 合并所有 chunks
            final_output_4d = torch.cat(processed_chunks, dim=1)  # [B, T, C, H*W]
            final_output_5d = final_output_4d.view(B, -1, C, H, W)  # [B, T, C, H, W]
            
            output = output_original + self.cfca_ar_scale * final_output_5d
            
            if debug_cfca:
                logger.info(f"✅ [cfca] 时序自回归处理完成 (输入: {output_original.shape}, 输出: {output.shape})")
        
        # ==================== 清理 LoRA 缩放 ====================
        if USE_PEFT_BACKEND:
            # 移除之前设置的 LoRA 缩放因子
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    @classmethod
    def from_pretrained_cus(cls, pretrained_model_path, subfolder=None, config_path=None, transformer_additional_kwargs={}):
        """
        自定义的预训练模型加载方法。
        
        这个方法会：
        1. 从指定路径加载配置文件（config.json）
        2. 根据配置创建模型实例
        3. 加载预训练权重（.safetensors 或 .bin 格式）
        4. 处理权重形状不匹配的情况（用于兼容不同版本）
        5. 返回加载好的模型
        
        Args:
            pretrained_model_path: 模型权重文件所在的目录
            subfolder: 子文件夹名称（如 "transformer" 或 "transformer_ema"）
            config_path: 配置文件所在的目录（如果与权重目录不同）
            transformer_additional_kwargs: 额外的模型配置参数（如 is_train_face, LFE 参数等）
        """
        # ==================== 确定配置文件和权重文件的路径 ====================
        if subfolder:
            # 这里指定了子文件夹transformer，会直接在子文件夹中查找，不执行下面的else
            config_path = config_path or pretrained_model_path
            config_file = os.path.join(config_path, subfolder, 'config.json') 
            pretrained_model_path = os.path.join(pretrained_model_path, subfolder)
        else:
            # 否则直接在根目录查找
            config_file = os.path.join(config_path or pretrained_model_path, 'config.json')

        print(f"Loading 3D transformer's pretrained weights from {pretrained_model_path} ...")

        # ==================== 加载配置文件 ====================
        if not os.path.isfile(config_file):
            raise RuntimeError(f"Configuration file '{config_file}' does not exist")

        # 读取 JSON 配置文件D:\Zotera\project\在FAM模块基础上加模块\EfficientViMBlock加上Mona\ckpts\transformer\config.json
        with open(config_file, "r") as f:
            config = json.load(f)
            
        # 🔧 修复：强制将 transformer_additional_kwargs 更新到 config 中
        # 但要先剔除 torch_dtype，因为它不是 config 参数，而是加载参数
        kwargs_to_update = transformer_additional_kwargs.copy()
        if 'torch_dtype' in kwargs_to_update:
            kwargs_to_update.pop('torch_dtype')
            
        # 确保 transformer_additional_kwargs (如 enable_mona=True) 能覆盖 config 中的默认值
        # config.update() 的行为：
        # 情况1：如果 kwargs_to_update 中的参数在 config 中已存在 → 会用新值覆盖旧值（优先级更高）
        # 情况2：如果 kwargs_to_update 中的参数在 config 中不存在 → 会添加新的键值对到 config 中
        config.update(kwargs_to_update)

        # ==================== 创建模型实例 ====================
        # 根据配置文件创建模型，并应用额外的参数（如 is_train_face, LFE 参数等）
        from diffusers.utils import WEIGHTS_NAME
        model = cls.from_config(config)#这行代码执行完，调用调用 ConsisIDTransformer3DModel 类的 __init__ 构造函数，内存里就诞生了一个全新但还是空壳的 ConsisIDTransformer3DModel 对象
        
        # ==================== 查找权重文件 ====================
        # 优先使用 .safetensors 格式（更安全），如果没有则使用 .bin 格式
        model_file = os.path.join(pretrained_model_path, WEIGHTS_NAME)
        model_file_safetensors = model_file.replace(".bin", ".safetensors")
        if os.path.exists(model_file):
            state_dict = torch.load(model_file, map_location="cpu")
        elif os.path.exists(model_file_safetensors):
            from safetensors.torch import load_file
            state_dict = load_file(model_file_safetensors)
        else:
            from safetensors.torch import load_file
            model_files_safetensors = glob.glob(os.path.join(pretrained_model_path, "*.safetensors"))
            state_dict = {}
            for model_file_safetensors in model_files_safetensors:
                _state_dict = load_file(model_file_safetensors)
                for key in _state_dict:
                    state_dict[key] = _state_dict[key]

        # ==================== 处理权重形状不匹配 ====================
        # 有时候预训练权重的形状与当前模型配置不完全匹配（例如版本升级）
        # 这里会尝试进行兼容性处理
        if model.state_dict()['patch_embed.proj.weight'].size() != state_dict['patch_embed.proj.weight'].size():
            new_shape   = model.state_dict()['patch_embed.proj.weight'].size()
            if len(new_shape) == 5:
                # 5D 张量：处理时间维度的扩展
                state_dict['patch_embed.proj.weight'] = state_dict['patch_embed.proj.weight'].unsqueeze(2).expand(new_shape).clone()
                state_dict['patch_embed.proj.weight'][:, :, :-1] = 0
            elif len(new_shape) == 2:
                if model.state_dict()['patch_embed.proj.weight'].size()[1] > state_dict['patch_embed.proj.weight'].size()[1]:
                    model.state_dict()['patch_embed.proj.weight'][:, :state_dict['patch_embed.proj.weight'].size()[1]] = state_dict['patch_embed.proj.weight']
                    model.state_dict()['patch_embed.proj.weight'][:, state_dict['patch_embed.proj.weight'].size()[1]:] = 0
                    state_dict['patch_embed.proj.weight'] = model.state_dict()['patch_embed.proj.weight']
                else:
                    model.state_dict()['patch_embed.proj.weight'][:, :] = state_dict['patch_embed.proj.weight'][:, :model.state_dict()['patch_embed.proj.weight'].size()[1]]
                    state_dict['patch_embed.proj.weight'] = model.state_dict()['patch_embed.proj.weight']
            else:
                if model.state_dict()['patch_embed.proj.weight'].size()[1] > state_dict['patch_embed.proj.weight'].size()[1]:
                    model.state_dict()['patch_embed.proj.weight'][:, :state_dict['patch_embed.proj.weight'].size()[1], :, :] = state_dict['patch_embed.proj.weight']
                    model.state_dict()['patch_embed.proj.weight'][:, state_dict['patch_embed.proj.weight'].size()[1]:, :, :] = 0
                    state_dict['patch_embed.proj.weight'] = model.state_dict()['patch_embed.proj.weight']
                else:
                    model.state_dict()['patch_embed.proj.weight'][:, :, :, :] = state_dict['patch_embed.proj.weight'][:, :model.state_dict()['patch_embed.proj.weight'].size()[1], :, :]
                    state_dict['patch_embed.proj.weight'] = model.state_dict()['patch_embed.proj.weight']

        # ==================== 过滤不匹配的权重 ====================
        # 调试信息：检查 proj_out 形状
        if 'proj_out.weight' in state_dict and 'proj_out.weight' in model.state_dict():
            model_shape = model.state_dict()['proj_out.weight'].shape
            ckpt_shape = state_dict['proj_out.weight'].shape
            print(f"\n[DEBUG] 形状检查:")
            print(f"  - 当前模型 proj_out.weight: {model_shape}")
            print(f"  - 权重文件 proj_out.weight: {ckpt_shape}")
            if model_shape != ckpt_shape:
                print(f"  ❌ 形状不匹配! 这就是为什么它被跳过了。")
                # 进一步分析原因
                p = config.get('patch_size', 2)
                pt = config.get('patch_size_t', None)
                c = config.get('out_channels', 16)
                print(f"  - 当前配置分析: patch_size={p}, patch_size_t={pt}, out_channels={c}")
                if pt is None:
                    print(f"    计算公式 (2D): {p}*{p}*{c} = {p*p*c}")
                else:
                    print(f"    计算公式 (3D): {p}*{p}*{pt}*{c} = {p*p*pt*c}")
            else:
                print(f"  ✅ 形状匹配。")
        
        # 只加载形状完全匹配的权重，跳过不匹配的（这些可能是新增的层）
        tmp_state_dict = {}
        unexpected_keys = []  # 收集 unexpected keys（权重里有但模型里没有的键）
        
        for key in state_dict:
            if key in model.state_dict().keys():
                # 键存在于模型中，检查形状是否匹配
                if model.state_dict()[key].size() == state_dict[key].size():
                    tmp_state_dict[key] = state_dict[key]
                else:
                    # 形状不匹配
                    print(key, "Size don't match, skip") # <--- 图一里那一大堆输出就是这里打印的
            else:
                # 键不存在于当前模型中（unexpected key）
                unexpected_keys.append(key)
        
        # 打印 unexpected keys 统计信息
        if unexpected_keys:
            print(f"\n### Unexpected keys (权重里有但模型里没有): {len(unexpected_keys)}")
            for key in unexpected_keys:
                print(f"  - {key}")
        else:
            print("\n### Unexpected keys: 0 (所有旧权重的键都在当前模型中找到了)")
        
        state_dict = tmp_state_dict # <--- 关键：state_dict 被替换成了过滤后的干净字典，这个 state_dict 里的每一个键，都保证是模型里确实存在的（且形状匹配的）
        #那些不匹配的键（即本该导致 unexpected keys 的键）在进入 load_state_dict 之前就已经被扔掉了。

        # ==================== 加载权重到模型并报告匹配形况 ====================
        # strict=False 允许部分权重缺失（例如新增的层）
        m, u = model.load_state_dict(state_dict, strict=False)
        print(f"\n### Missing keys (模型里有但权重里没有): {len(m)}")
        print(m)  # 打印缺失的键（通常是新增的层，会使用随机初始化）
        #Missing Keys (缺失的键)：模型里定义的所有参数，权重文件里全都有
        #Unexpected Keys (意外的键)：你的供体文件里有这个权重，但是你的模型身躯上没有对应的插槽

        # ==================== 打印模型参数统计 ====================
        # 统计不同组件的参数量（用于调试和了解模型结构）
        params = [p.numel() if "mamba" in n else 0 for n, p in model.named_parameters()]
        print(f"### Mamba Parameters: {sum(params) / 1e6} M")

        params = [p.numel() if "attn1." in n else 0 for n, p in model.named_parameters()]
        print(f"### attn1 Parameters: {sum(params) / 1e6} M")

        # ==================== 返回加载好的模型 ====================
        return model

if __name__ == '__main__':
    device = "cuda"
    weight_dtype = torch.bfloat16
    # pretrained_model_name_or_path = "THUDM/CogVideoX1.5-5B-I2V"
    pretrained_model_name_or_path = "BestWishYsh/ConsisID-preview"

    transformer_additional_kwargs={
        'torch_dtype': weight_dtype,
        'revision': None,
        'variant': None,
        'is_train_face': True,
        'is_kps': False,
        'LFE_num_tokens': 32,
        'LFE_output_dim': 2048,
        'LFE_num_heads': 16,
        'cross_attn_interval': 2,
    }

    transformer = ConsisIDTransformer3DModel.from_pretrained_cus(
        pretrained_model_name_or_path,
        subfolder="transformer",
        transformer_additional_kwargs=transformer_additional_kwargs,
    )

    transformer.to(device, dtype=weight_dtype)
    for param in transformer.parameters():
        param.requires_grad = False
    transformer.eval()

    b = 1
    dim = 32
    pixel_values     = torch.ones(b, 49, 3, 480, 720).to(device, dtype=weight_dtype)
    noisy_latents    = torch.ones(b, 13, dim, 60, 90).to(device, dtype=weight_dtype)
    target           = torch.ones(b, 13, dim, 60, 90).to(device, dtype=weight_dtype)
    latents          = torch.ones(b, 13, dim, 60, 90).to(device, dtype=weight_dtype)
    prompt_embeds    = torch.ones(b, 226, 4096).to(device, dtype=weight_dtype)
    if "1.5" in pretrained_model_name_or_path:
        image_rotary_emb = (torch.ones(9450, 64).to(device, dtype=weight_dtype), torch.ones(9450, 64).to(device, dtype=weight_dtype))
    else:
        image_rotary_emb = (torch.ones(17550, 64).to(device, dtype=weight_dtype), torch.ones(17550, 64).to(device, dtype=weight_dtype))
    timesteps        = torch.tensor([311]).to(device, dtype=weight_dtype)
    ofs_emb          = torch.tensor([2.]).to(device, dtype=weight_dtype) if "1.5" in pretrained_model_name_or_path else None
    id_vit_hidden    = [torch.ones([1, 577, 1024]).to(device, dtype=weight_dtype)] * 5
    id_cond          = torch.ones(b, 1280).to(device, dtype=weight_dtype)
    assert len(timesteps) == b

    # Sample noise that will be added to the latents
    patch_size_t = transformer.config.patch_size_t
    if patch_size_t is not None:
        ncopy = noisy_latents.shape[1] % patch_size_t
        # Copy the first frame ncopy times to match patch_size_t
        first_frame = noisy_latents[:, :1, :, :, :]  # Get first frame [B, 1, C, H, W]
        noisy_latents = torch.cat([first_frame.repeat(1, ncopy, 1, 1, 1), noisy_latents], dim=1)
        assert noisy_latents.shape[1] % patch_size_t == 0

    model_output = transformer(
                    hidden_states=noisy_latents,
                    encoder_hidden_states=prompt_embeds,
                    timestep=timesteps,
                    ofs=ofs_emb,
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False,
                    id_vit_hidden=id_vit_hidden if id_vit_hidden is not None else None,
                    id_cond=id_cond if id_cond is not None else None,
                )[0]

    print(model_output)
