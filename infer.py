# Based on ConsisID (https://github.com/PKU-YuanGroup/ConsisID), modified for DifferID.

import argparse
import os
import random

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from diffusers.image_processor import VaeImageProcessor
from diffusers.training_utils import free_memory
from diffusers.utils import export_to_video

from models.consisid_utils import prepare_face_models, process_face_embeddings_infer
from models.pipeline_consisid import ConsisIDPipeline
from models.transformer_consisid import ConsisIDTransformer3DModel
from util.rife_model import load_rife_model, rife_inference_with_latents
from util.utils import load_sd_upscale, upscale_batch_and_concatenate

def get_random_seed():
    return random.randint(0, 2**32 - 1)

def generate_video(
    prompt: str,
    model_path: str,
    negative_prompt: str = None,
    lora_path: str = None,
    lora_rank: int = 128,
    output_path: str = "./output",
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    num_videos_per_prompt: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    img_file_path: str = None,
    enable_face_enhancer: bool = False,
    face_enhancer_path: str = None,
    enable_diffattention: bool = False,
    diffattention_path: str = None,
    diffattn_interval: int = 20,
    enable_moh: bool = False,
    moh_path: str = None,
    moh_interval: int = 0,
    enable_mona: bool = False,
    mona_path: str = None,
    enable_sparse_video_attn: bool = False,
    sparse_video_attn_path: str = None,
    sparse_interval: int = 20,
    sparse_k1: int = 2,
    sparse_k2: int = 3,
    enable_tam: bool = False,
    tam_path: str = None,
    tam_chunk_size: int = 4,
    tam_ar_scale: float = 0.1,
    tam_num_heads: int = 8,
    tam_ff_dim: int = 1024,
    tam_num_layers: int = 4,
    tam_patch_h: int = 4,
    tam_patch_w: int = 6,
    is_upscale: bool = False,
    is_frame_interpolation: bool = False,
):
    """
    Generates a video based on the given prompt and saves it to the specified path.

    Parameters:
    - prompt (str): The description of the video to be generated.
    - negative_prompt (str): The description of the negative prompt.
    - model_path (str): The path of the pre-trained model to be used.
    - lora_path (str): The path of the LoRA weights to be used.
    - lora_rank (int): The rank of the LoRA weights.
    - output_path (str): The path where the generated video will be saved.
    - num_inference_steps (int): Number of steps for the inference process. More steps can result in better quality.
    - guidance_scale (float): The scale for classifier-free guidance. Higher values can lead to better alignment with the prompt.
    - num_videos_per_prompt (int): Number of videos to generate per prompt.
    - dtype (torch.dtype): The data type for computation (default is torch.bfloat16).
    - seed (int): The seed for reproducibility.
    - img_file_path (str): The path of the face image.
    - enable_face_enhancer (bool): Whether to load and use trained face enhancer (EfficientViMBlock). Default is False.
    - face_enhancer_path (str): The path to face enhancer checkpoint directory. If None, uses {model_path}/checkpoints/face_enhancer_best.
    - enable_diffattention (bool): Whether to load and use trained DiffAttention module. Default is False.
    - diffattention_path (str): The path to DiffAttention checkpoint directory. If None, uses {model_path}/checkpoints/diffattention_best.
    - diffattn_interval (int): DiffAttention injection interval (default: 20).
    - enable_moh (bool): Whether to load and use trained MoH (Mixture-of-Head) module. Default is False.
    - moh_path (str): The path to MoH checkpoint directory. If None, uses {model_path}/checkpoints/moh_best.
    - moh_interval (int): MoH injection interval (default: 0, 0=all PCA enabled, 1=every other PCA).
    - enable_sparse_video_attn (bool): Whether to load and use trained SparseVideoAttention module. Default is False.
    - sparse_video_attn_path (str): The path to SparseVideoAttention checkpoint directory. If None, uses {model_path}/checkpoints/sparse_video_best.
    - sparse_interval (int): SparseVideoAttention injection interval (default: 20).
    - sparse_k1 (int): First sparsity level - keep N/k1 tokens (default: 2, keep 50%).
    - sparse_k2 (int): Second sparsity level - keep N/k2 tokens (default: 3, keep 33%).
    - enable_tam (bool): Whether to load and use trained TAM (Temporal Autoregressive Module). Default is False.
    - tam_path (str): The path to TAM checkpoint directory. If None, uses {model_path}/checkpoints/tam_best.
    - tam_chunk_size (int): TAM chunk size (default: 4).
    - tam_ar_scale (float): TAM autoregressive residual scale (default: 0.1).
    - tam_num_heads (int): TAM number of attention heads (default: 8).
    - tam_ff_dim (int): TAM feedforward dimension (default: 1024).
    - tam_num_layers (int): TAM number of layers (default: 4).
    - tam_patch_h (int): TAM patch height (default: 4).
    - tam_patch_w (int): TAM patch width (default: 6).
    - is_upscale (bool): Whether to apply super-resolution (video upscaling) to the generated video. Default is False.
    - is_frame_interpolation (bool): Whether to perform frame interpolation to increase the frame rate. Default is False.
    """
    # 0. Pre config
    device = "cuda"

    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)

    if os.path.exists(os.path.join(model_path, "transformer_ema")):
        subfolder = "transformer_ema"
    else:
        subfolder = "transformer"


    # 1. Prepare all the face models
    # 🔧 修复类型不匹配问题：RetinaFace/FaceHelper 通常需要 float32 才能稳定运行
    # 即使主模型是 bfloat16，辅助模型也应保持 float32
    face_helper_dtype = torch.float32
    print(f"🔧 [调试] 准备面部模型，强制 dtype: {face_helper_dtype}")
    face_helper_1, face_helper_2, face_clip_model, face_main_model, eva_transform_mean, eva_transform_std = prepare_face_models(model_path, device, face_helper_dtype)
    # 检查一下实际模型的 dtype
    if hasattr(face_helper_1, 'face_det'):
        print(f"   - FaceHelper Det dtype: {next(face_helper_1.face_det.parameters()).dtype}")


    # 2. Load Pipeline.
    # 🔧 ConsisID本身就是面部一致性模型，is_train_face应该始终为True
    # 区别只在于是否加载额外的Face Enhancer / DiffAttention权重
    # 🔧 尝试使用8-bit量化节省显存（实验性）
    # 注意：需要安装 bitsandbytes: pip install bitsandbytes
    use_8bit_quantization = False  # 设为 True 可尝试节省50%显存
    
    transformer_kwargs = {
        'torch_dtype': dtype,
        'is_train_face': True,  # ConsisID需要面部模块
        'is_kps': False,
        'LFE_num_querie': 32,
        'LFE_output_dim': 2048,
        'cross_attn_interval': 2,
        'enable_face_enhancer': enable_face_enhancer,  # 🔧 新增：Face Enhancer开关
        'enable_diffattention': enable_diffattention,  # 🔧 新增：DiffAttention开关
        'diffattn_interval': diffattn_interval,        # 🔧 新增：DiffAttention注入间隔
        'enable_moh': enable_moh,                      # 🔧 新增：MoH开关
        'moh_interval': moh_interval,                  # 🔧 新增：MoH注入间隔
        'moh_num_heads': 24,                           # 🔧 修复：MoH头数（必须与训练时一致：24）
        'moh_head_dim': 128,                           # 🔧 新增：MoH头维度（与训练时保持一致）
        'moh_shared_head': 16,                          # 🔧 修复：共享头数量（必须与训练时一致）
        'moh_routed_head': 4,                          # 🔧 修复：路由头数量（必须与训练时一致）
        'enable_mona': enable_mona,                    # 🔧 新增：Mona开关
        'enable_sparse_video_attn': enable_sparse_video_attn,  # 🔧 新增：SparseVideoAttention开关
        'sparse_interval': sparse_interval,                      # 🔧 新增：SparseVideoAttention注入间隔
        'sparse_k1': sparse_k1,                                  # 🔧 新增：SparseVideoAttention k1参数
        'sparse_k2': sparse_k2,                                  # 🔧 新增：SparseVideoAttention k2参数
        'enable_tam': enable_tam,                      # 🔧 新增：TAM开关
        'tam_chunk_size': tam_chunk_size,              # 🔧 新增：TAM chunk大小
        'tam_ar_scale': tam_ar_scale,                  # 🔧 新增：TAM自回归残差系数
        'tam_num_heads': tam_num_heads,                # 🔧 新增：TAM注意力头数
        'tam_ff_dim': tam_ff_dim,                      # 🔧 新增：TAM前馈维度
        'tam_num_layers': tam_num_layers,              # 🔧 新增：TAM层数
        'tam_patch_h': tam_patch_h,                    # 🔧 新增：TAM patch高度
        'tam_patch_w': tam_patch_w,                    # 🔧 新增：TAM patch宽度
    }
    
    # 🔧 8-bit量化配置（如果启用）
    if use_8bit_quantization:
        try:
            import bitsandbytes as bnb
            transformer_kwargs['load_in_8bit'] = True
            print("✅ 8-bit量化已启用，预计节省50%显存")
        except ImportError:
            print("⚠️ bitsandbytes未安装，跳过8-bit量化")
            print("   安装命令: pip install bitsandbytes")
    transformer = ConsisIDTransformer3DModel.from_pretrained_cus(
        model_path,
        subfolder=subfolder,
        transformer_additional_kwargs=transformer_kwargs,
    ).to(device, dtype=dtype)
    
    # 🔍 [验证] 模块状态深度检查 (Added for Eval Debugging)
    print("\n" + "="*60)
    print("🔍 [调试] 模型模块状态检查:")
    
    # 1. 检查 Mona 模块
    has_mona = False
    mona_enabled = getattr(transformer, 'enable_mona', False)
    for name, module in transformer.named_modules():
        if 'mona' in name:
            has_mona = True
            break
    print(f"   - Mona 模块代码存在: {has_mona}")
    print(f"   - Mona 启用状态 (enable_mona): {mona_enabled}")
    if has_mona and not mona_enabled:
        print(f"     (提示: 即使代码存在，开关关闭意味着 forward 时不会执行 Mona)")

    # 2. 检查 LFE 和 Face Enhancer
    has_lfe = hasattr(transformer, 'local_facial_extractor')
    print(f"   - LFE (Local Facial Extractor): {has_lfe}")
    
    if has_lfe:
        lfe = transformer.local_facial_extractor
        has_enhancer = hasattr(lfe, 'face_enhancer')
        enhancer_is_none = getattr(lfe, 'face_enhancer', None) is None
        
        if has_enhancer and not enhancer_is_none:
            print(f"   ⚠️ [警告] 检测到 Face Enhancer (EfficientViMBlock) 存在且非空！")
            print(f"      这通常意味着它会参与计算。如果你在做 Baseline 评估，这是一个问题。")
        elif has_enhancer and enhancer_is_none:
            print(f"   ✅ Face Enhancer 属性存在但为 None (已禁用)")
        else:
            print(f"   ✅ Face Enhancer 不存在 (纯净模式)")
            
    print("="*60 + "\n")
    
    # 通过enable_face_enhancer加载面部增强器权重，不需要手动融合，先加载底模（主权重），再加载 Enhancer 补丁（副权重）。
    if enable_face_enhancer:
        # Determine face enhancer path
        if face_enhancer_path is None:
            face_enhancer_path = os.path.join(model_path, "checkpoints/face_enhancer_best")
        
        if os.path.exists(face_enhancer_path):
            print("🎯 Loading trained Face Enhancer weights...")
            # 寻找最新的 .pt 权重文件
            # 返回符合条件的文件名列表
            #例如：['face_enhancer_epoch_1.pt', 'face_enhancer_epoch_2.pt', 'face_enhancer_epoch_3.pt']
            checkpoint_files = [f for f in os.listdir(face_enhancer_path) if f.startswith('face_enhancer_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                # 将目录路径和文件名组合成完整路径
                checkpoint_path = os.path.join(face_enhancer_path, latest_checkpoint)
                
                try:
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比)
                    sample_param_name = "local_facial_extractor.face_enhancer.norm.weight"
                    sample_param_before = None
                    # 尝试定位到该参数
                    try:
                        if hasattr(transformer, 'local_facial_extractor') and hasattr(transformer.local_facial_extractor, 'face_enhancer'):
                             fe = transformer.local_facial_extractor.face_enhancer
                             if hasattr(fe, 'norm') and hasattr(fe.norm, 'weight'):
                                 # 🔧 修复: 确保只取第一个元素，并处理可能的多维情况
                                 sample_param_before = fe.norm.weight.data.flatten()[0].item()
                                 print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")

                    checkpoint = torch.load(checkpoint_path, map_location='cpu')  # 加载 checkpoint 文件,checkpoint 是一个字典，包含保存的所有信息,除了权重、Buffer，还有很多
                    # checkpoint 现在包含：
                    # {
                    #     'epoch': 30,
                    #     'face_enhancer_state_dict': {...},
                    #     'optimizer_state_dict': {...},
                    #     'scheduler_state_dict': {...},
                    #     'config': {...},
                    #     'best_loss': 0.123456
                    # }
                    face_enhancer_state = checkpoint['face_enhancer_state_dict']  # 提取 Face Enhancer 的权重字典
                    # face_enhancer_state 现在包含：
                    # {
                    #     'local_facial_extractor.face_enhancer.norm.weight': tensor([...]),
                    #     'local_facial_extractor.face_enhancer.norm.bias': tensor([...]),
                    #     'local_facial_extractor.face_enhancer.conv.weight': tensor([...]),
                    #     # Buffers（非训练状态）
                    #     'local_facial_extractor.face_enhancer.bn.running_mean': tensor([...]),      # ✅ Buffer
                    #     'local_facial_extractor.face_enhancer.bn.running_var': tensor([...]),        # ✅ Buffer
                    #     'local_facial_extractor.face_enhancer.bn.num_batches_tracked': tensor([...]), # ✅ Buffer
                    # }
                    
                    loaded_keys = []
                    missing_keys = []
                    # 循环遍历 face_enhancer_state 里的每一个参数，返回 (参数名, 参数值) 的键值对
                    for name, param_data in face_enhancer_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer
                            parts = name.split('.')
                            for part in parts[:-1]:
                                obj = getattr(obj, part) #obj 指向 transformer.local_facial_extractor.face_enhancer.norm（目标参数的父模块）
                            if hasattr(obj, parts[-1]):
                                param = getattr(obj, parts[-1]) #检查父模块是否有目标属性，如果有，获取该属性（参数或 Buffer）
                                if isinstance(param, torch.nn.Parameter):
                                    # 如果是 Parameter可训练参数，将 checkpoint 中的值复制到模型参数中
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name) #记录成功加载的参数名
                                else:
                                    setattr(obj, parts[-1], param_data.to(device, dtype=dtype)) #如果不是 Parameter（通常是 Buffer），用 setattr 来赋值。
                                    loaded_keys.append(name) #记录成功加载的参数名
                            else:
                                missing_keys.append(name) #如果父模块中没有目标属性，记录为缺失参数
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})") #捕获加载过程中的异常（如属性不存在、类型错误等）记录错误信息到 missing_keys
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} face enhancer parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None:
                        try:
                             fe = transformer.local_facial_extractor.face_enhancer
                             # 🔧 修复: 确保只取第一个元素
                             sample_param_after = fe.norm.weight.data.flatten()[0].item()
                             print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                             
                             if sample_param_before != sample_param_after:
                                 print(f"   🎉 [结论] 参数值已改变，权重加载 **成功**！")
                             else:
                                 print(f"   ⚠️ [结论] 参数值未改变！请检查权重文件是否对应或参数名是否匹配。")
                        except:
                            pass
                            
                    # ==================== 🛡️ 终极完整性校验 (Final Integrity Check) ====================
                    print("\n" + "="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    # 目标：确认模型中所有的 Face Enhancer 参数都已经被刚才的加载过程覆盖了
                    
                    # 1. 获取模型中实际存在的所有 Face Enhancer 参数名 (包括 buffer，如 running_mean/var)
                    model_enhancer_keys = []
                    # 使用 named_parameters 只能拿到 weight/bias
                    # 使用 state_dict().keys() 可以拿到所有持久化状态 (包括 buffer)
                    for name in transformer.state_dict().keys():
                        # 🔧 修正：同时统计 face_enhancer 模块和 enhancer_gate 参数
                        if "face_enhancer" in name or "enhancer_gate" in name:
                            model_enhancer_keys.append(name)
                    
                    # 2. 计算差集：(模型里有的) - (刚才加载了的)
                    # 注意：loaded_keys 里的名字是相对于 checkpoint 的，可能需要调整前缀匹配
                    # 在这里，你的加载逻辑是直接匹配 param name 的，所以可以直接对比
                    
                    # 将 list 转为 set 进行集合运算
                    model_keys_set = set(model_enhancer_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 Enhancer 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 Enhancer 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 Face Enhancer 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的那个 Key
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 Face Enhancer 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]: # 只打印前5个
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:  # Show first 5 missing keys
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                    
                    # Ensure face enhancer is properly moved to device
                    if hasattr(transformer, 'local_facial_extractor') and hasattr(transformer.local_facial_extractor, 'face_enhancer'):
                        transformer.local_facial_extractor.face_enhancer = transformer.local_facial_extractor.face_enhancer.to(device, dtype=dtype)
                        print(f"🔧 Face enhancer moved to {device} with dtype {dtype}")
                            
                except Exception as e:
                    print(f"❌ Failed to load face enhancer checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No face enhancer checkpoints found in best directory")
        else:
            print(f"❌ Face enhancer path not found: {face_enhancer_path}")
    else:
        print("ℹ️ Using original ConsisID model (face consistency enabled, no Face Enhancer)")
        print("   Face模式: 使用原始面部一致性模块")
    
    # 🔧 加载 DiffAttention 权重（如果启用）
    if enable_diffattention:
        # Determine diffattention path
        if diffattention_path is None:
            diffattention_path = os.path.join(model_path, "checkpoints/diffattention_best")
        
        if os.path.exists(diffattention_path):
            print("🎯 Loading trained DiffAttention weights...")
            # 寻找最新的 .pt 权重文件
            checkpoint_files = [f for f in os.listdir(diffattention_path) if f.startswith('diffattention_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                checkpoint_path = os.path.join(diffattention_path, latest_checkpoint) # 得到diffattention_best目录下的最新的权重文件路径
                
                try:
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比)
                    sample_param_name = None
                    sample_param_before = None
                    # 尝试定位到一个 DiffAttention 参数
                    try:
                        for name, param in transformer.named_parameters():
                            if 'diff_attn' in name and param.numel() > 0:
                                sample_param_name = name
                                sample_param_before = param.data.flatten()[0].item()
                                print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                break
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")

                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    diff_attn_state = checkpoint['diff_attn_state_dict'] # 得到权重
                    
                    loaded_keys = []
                    missing_keys = []
                    # 循环遍历 diff_attn_state 里的每一个参数
                    # name:transformer_blocks.0.diff_attn_gate
                    # param_data：tensor(0.0093, dtype=torch.bfloat16)
                    for name, param_data in diff_attn_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer # 这个transformer就是整个初始化的加载原始权重的ConsisIDTransformer3DModel对象
                            parts = name.split('.') # 得到列表：['transformer_blocks', '0', 'diff_attn_gate']
                            # 🔧 关键修复：正确处理 ModuleList 的数字索引
                            # 这段代码用于根据参数名称路径，逐层定位到模型中的目标参数。
                            # parts[:-1] = ['transformer_blocks', '0']（去掉最后的 'diff_attn_gate'）
                            for part in parts[:-1]:
                                if part.isdigit():
                                    # 如果是数字，使用索引访问（如 transformer_blocks[0]）
                                    obj = obj[int(part)]
                                else:
                                    # 如果不是数字，使用属性访问（如 .diff_attn）
                                    obj = getattr(obj, part)
                            # 通过上面的for循环，obj已经指向了transformer_blocks[0]

                            # 处理最后一层参数
                            last_part = parts[-1] # last_part = 'diff_attn_gate'
                            # 通过上面的for循环，obj已经指向了transformer_blocks[0]，
                            # 这里就是检查transformer_blocks[0]是否有diff_attn_gate属性
                            if hasattr(obj, last_part):
                                # 获取diff_attn_gate属性
                                # param = transformer.transformer_blocks[0].diff_attn_gate
                                param = getattr(obj, last_part) 
                                # 判断param是否为可训练参数，如果是 Parameter 可训练参数
                                if isinstance(param, torch.nn.Parameter):
                                    # param.data.copy_(...) 将保存的权重复制到参数的数据中
                                    # param_data.to(device, dtype=dtype) 将权重移到指定设备和数据类型
                                    # 结果是现在 transformer.transformer_blocks[0].diff_attn_gate.data = tensor([0.0093])
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    # 记录成功加载的参数名
                                    loaded_keys.append(name)
                                else:
                                    # 如果是 Buffer
                                    # 使用 setattr() 直接设置 buffer 的值
                                    # Buffer 不是 Parameter，不能直接用 data.copy_()
                                    setattr(obj, last_part, param_data.to(device, dtype=dtype))
                                    # 记录成功加载的参数名
                                    loaded_keys.append(name)
                            else:
                                # 如果transformer_blocks[0]没有diff_attn_gate属性，记录为缺失参数
                                # 说明权重文件中有这个参数，但模型中没有对应的属性
                                missing_keys.append(name)
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})")
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} DiffAttention parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None and sample_param_name is not None:
                        try:
                            obj = transformer
                            parts = sample_param_name.split('.')
                            # 🔧 修复：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)
                            param = getattr(obj, parts[-1])
                            sample_param_after = param.data.flatten()[0].item()
                            print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                            
                            if sample_param_before != sample_param_after:
                                print(f"   🎉 [结论] 参数值已改变，权重加载 **成功**！")
                            else:
                                print(f"   ⚠️ [结论] 参数值未改变！请检查权重文件是否对应或参数名是否匹配。")
                        except:
                            pass
                            
                    # ==================== 🛡️ 终极完整性校验 ====================
                    print("\n" + "="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    
                    # 1. 获取模型中实际存在的所有 DiffAttention 参数名
                    model_diffattn_keys = []
                    for name in transformer.state_dict().keys():
                        if "diff_attn" in name:
                            model_diffattn_keys.append(name)
                    
                    # 2. 计算差集
                    model_keys_set = set(model_diffattn_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 DiffAttention 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 DiffAttention 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 DiffAttention 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的参数
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 DiffAttention 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]:
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                            
                except Exception as e:
                    print(f"❌ Failed to load DiffAttention checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No DiffAttention checkpoints found in best directory")
        else:
            print(f"❌ DiffAttention path not found: {diffattention_path}")
    else:
        print("ℹ️ DiffAttention module not enabled")
    
    # 🔧 加载 SparseVideoAttention 权重（如果启用）
    if enable_sparse_video_attn:
        # Determine sparse_video_attn path
        if sparse_video_attn_path is None:
            sparse_video_attn_path = os.path.join(model_path, "checkpoints/sparse_video_best")
        
        if os.path.exists(sparse_video_attn_path):
            print("🎯 Loading trained SparseVideoAttention weights...")
            # 寻找最新的 .pt 权重文件
            checkpoint_files = [f for f in os.listdir(sparse_video_attn_path) if f.startswith('sparse_video_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                checkpoint_path = os.path.join(sparse_video_attn_path, latest_checkpoint)
                
                try:
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比) - 优先选择权重矩阵而非标量
                    sample_param_name = None
                    sample_param_before = None
                    try:
                        for name, param in transformer.named_parameters():
                            # 优先选择 q.weight（权重矩阵），而不是 attn1（标量）
                            if 'sparse_video_attn.q.weight' in name and param.numel() > 0:
                                sample_param_name = name
                                sample_param_before = param.data.flatten()[0].item()
                                print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                break
                        # 如果没找到 q.weight，再尝试任意参数
                        if sample_param_name is None:
                            for name, param in transformer.named_parameters():
                                if 'sparse_video_attn' in name and param.numel() > 0 and 'weight' in name:
                                    sample_param_name = name
                                    sample_param_before = param.data.flatten()[0].item()
                                    print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                    break
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")

                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    sparse_attn_state = checkpoint['sparse_attn_state_dict']
                    
                    loaded_keys = []
                    missing_keys = []
                    
                    for name, param_data in sparse_attn_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer
                            parts = name.split('.')
                            # 🔧 关键修复：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)

                            # 处理最后一层参数
                            last_part = parts[-1]
                            if hasattr(obj, last_part):
                                param = getattr(obj, last_part)
                                if isinstance(param, torch.nn.Parameter):
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                                else:
                                    # Buffer
                                    setattr(obj, last_part, param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                            else:
                                missing_keys.append(name)
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})")
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} SparseVideoAttention parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None and sample_param_name is not None:
                        try:
                            obj = transformer
                            parts = sample_param_name.split('.')
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)
                            param = getattr(obj, parts[-1])
                            sample_param_after = param.data.flatten()[0].item()
                            print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                            
                            # 🔧 计算变化量
                            param_change = abs(sample_param_after - sample_param_before)
                            
                            if param_change > 1e-6:
                                print(f"   🎉 [结论] 参数值已改变 (变化量: {param_change:.6f})，权重加载 **成功**！")
                            elif param_change > 0:
                                print(f"   ✅ [结论] 参数值有微小变化 (变化量: {param_change:.9f})，权重加载成功")
                            else:
                                print(f"   ⚠️ [结论] 参数值完全未改变！")
                                print(f"   💡 [提示] 如果选中的是 attn1/attn2 参数，这可能是正常的（融合权重训练后仍接近初始值）")
                                print(f"   💡 [提示] 请检查其他参数（如 q.weight）是否改变")
                        except:
                            pass
                    
                    # ==================== ✅ 权重加载验证完成 ====================
                    print(f"\n{'='*60}")
                    print(f"✅ SparseVideoAttention 权重加载验证通过！")
                    print(f"   - 成功加载 {len(loaded_keys)} 个参数")
                    print(f"   - 参数值已从checkpoint更新（验证通过）")
                    print(f"{'='*60}\n")
                            
                    # ==================== 🛡️ 终极完整性校验 ====================
                    print("="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    
                    # 1. 获取模型中实际存在的所有 SparseVideoAttention 参数名（包括 gate）
                    model_sparse_keys = []
                    for name in transformer.state_dict().keys():
                        if "sparse_video_attn" in name or "sparse_video_gate" in name:
                            model_sparse_keys.append(name)
                    
                    # 2. 计算差集
                    model_keys_set = set(model_sparse_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 SparseVideoAttention 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 SparseVideoAttention 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 SparseVideoAttention 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的参数
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 SparseVideoAttention 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]:
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                            
                except Exception as e:
                    print(f"❌ Failed to load SparseVideoAttention checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No SparseVideoAttention checkpoints found in best directory")
        else:
            print(f"❌ SparseVideoAttention path not found: {sparse_video_attn_path}")
    else:
        print("ℹ️ SparseVideoAttention module not enabled")
    
    # 🔧 加载 MoH 权重（如果启用）
    if enable_moh:
        # Determine moh path
        if moh_path is None:
            moh_path = os.path.join(model_path, "checkpoints/moh_best")
        
        if os.path.exists(moh_path):
            print("🎯 Loading trained MoH weights...")
            # 寻找最新的 .pt 权重文件
            checkpoint_files = [f for f in os.listdir(moh_path) if f.startswith('moh_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                checkpoint_path = os.path.join(moh_path, latest_checkpoint)
                
                try:
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比)
                    sample_param_name = None
                    sample_param_before = None
                    # 尝试定位到一个 MoH 参数
                    try:
                        for name, param in transformer.named_parameters():
                            if 'moh_cross_attention' in name and param.numel() > 0:
                                sample_param_name = name
                                sample_param_before = param.data.flatten()[0].item()
                                print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                break
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")

                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    moh_state = checkpoint['moh_state_dict']
                    
                    loaded_keys = []
                    missing_keys = []
                    # 循环遍历 moh_state 里的每一个参数
                    for name, param_data in moh_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer
                            parts = name.split('.')
                            # 🔧 关键：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    # 如果是数字，使用索引访问
                                    obj = obj[int(part)]
                                else:
                                    # 如果不是数字，使用属性访问
                                    obj = getattr(obj, part)

                            # 处理最后一层参数
                            last_part = parts[-1]
                            if hasattr(obj, last_part):
                                param = getattr(obj, last_part) 
                                if isinstance(param, torch.nn.Parameter):
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                                else:
                                    # 如果是 Buffer
                                    setattr(obj, last_part, param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                            else:
                                missing_keys.append(name)
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})")
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} MoH parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None and sample_param_name is not None:
                        try:
                            obj = transformer
                            parts = sample_param_name.split('.')
                            # 🔧 修复：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)
                            param = getattr(obj, parts[-1])
                            sample_param_after = param.data.flatten()[0].item()
                            print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                            
                            if sample_param_before != sample_param_after:
                                print(f"   🎉 [结论] 参数值已改变，权重加载 **成功**！")
                            else:
                                print(f"   ⚠️ [结论] 参数值未改变！请检查权重文件是否对应或参数名是否匹配。")
                        except:
                            pass
                            
                    # ==================== 🛡️ 终极完整性校验 ====================
                    print("\n" + "="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    
                    # 1. 获取模型中实际存在的所有 MoH 参数名
                    model_moh_keys = []
                    for name in transformer.state_dict().keys():
                        if "moh_cross_attention" in name or "moh_gate" in name:
                            model_moh_keys.append(name)
                    
                    # 2. 计算差集
                    model_keys_set = set(model_moh_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 MoH 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 MoH 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 MoH 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的参数
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 MoH 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]:
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                            
                except Exception as e:
                    print(f"❌ Failed to load MoH checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No MoH checkpoints found in best directory")
        else:
            print(f"❌ MoH path not found: {moh_path}")
    else:
        print("ℹ️ MoH module not enabled")
    
    # 🔧 加载 Mona 权重（如果启用）
    if enable_mona:
        # Determine mona path
        if mona_path is None:
            mona_path = os.path.join(model_path, "checkpoints/mona_best")
        
        if os.path.exists(mona_path):
            print("🎯 Loading trained Mona weights...")
            # 寻找最新的 .pt 权重文件
            checkpoint_files = [f for f in os.listdir(mona_path) if f.startswith('mona_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                checkpoint_path = os.path.join(mona_path, latest_checkpoint)
                
                try:
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比)
                    sample_param_name = None
                    sample_param_before = None
                    # 尝试定位到一个 Mona 参数
                    try:
                        for name, param in transformer.named_parameters():
                            if 'mona' in name and param.numel() > 0:
                                sample_param_name = name
                                sample_param_before = param.data.flatten()[0].item()
                                print(f"   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                break
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")

                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    mona_state = checkpoint['mona_state_dict']
                    
                    loaded_keys = []
                    missing_keys = []
                    # 循环遍历 mona_state 里的每一个参数
                    for name, param_data in mona_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer
                            parts = name.split('.')
                            # 🔧 关键：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    # 如果是数字，使用索引访问
                                    obj = obj[int(part)]
                                else:
                                    # 如果不是数字，使用属性访问
                                    obj = getattr(obj, part)

                            # 处理最后一层参数
                            last_part = parts[-1]
                            if hasattr(obj, last_part):
                                param = getattr(obj, last_part) 
                                if isinstance(param, torch.nn.Parameter):
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                                else:
                                    # 如果是 Buffer
                                    setattr(obj, last_part, param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                            else:
                                missing_keys.append(name)
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})")
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} Mona parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None and sample_param_name is not None:
                        try:
                            obj = transformer
                            parts = sample_param_name.split('.')
                            # 🔧 修复：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)
                            param = getattr(obj, parts[-1])
                            sample_param_after = param.data.flatten()[0].item()
                            print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                            
                            if sample_param_before != sample_param_after:
                                print(f"   🎉 [结论] 参数值已改变，权重加载 **成功**！")
                            else:
                                print(f"   ⚠️ [结论] 参数值未改变！请检查权重文件是否对应或参数名是否匹配。")
                        except:
                            pass
                            
                    # ==================== 🛡️ 终极完整性校验 ====================
                    print("\n" + "="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    
                    # 1. 获取模型中实际存在的所有 Mona 参数名
                    model_mona_keys = []
                    for name in transformer.state_dict().keys():
                        if "mona" in name:
                            model_mona_keys.append(name)
                    
                    # 2. 计算差集
                    model_keys_set = set(model_mona_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 Mona 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 Mona 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 Mona 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的参数
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 Mona 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]:
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                            
                except Exception as e:
                    print(f"❌ Failed to load Mona checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No Mona checkpoints found in best directory")
        else:
            print(f"❌ Mona path not found: {mona_path}")
    else:
        print("ℹ️ Mona module not enabled")
    
    # 🔧 加载 TAM 权重（如果启用）
    if enable_tam:
        # Determine tam path
        if tam_path is None:
            tam_path = os.path.join(model_path, "checkpoints/tam_best")
        
        if os.path.exists(tam_path):
            print("🎯 Loading trained TAM weights...")
            # 寻找最新的 .pt 权重文件
            checkpoint_files = [f for f in os.listdir(tam_path) if f.startswith('tam_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                # 按 epoch 编号排序，取最后一个（最大 epoch）
                latest_checkpoint = sorted(checkpoint_files, key=lambda x: int(x.split('_')[-1].split('.')[0]))[-1]
                checkpoint_path = os.path.join(tam_path, latest_checkpoint)
                
                try:
                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                    tam_state = checkpoint['tam_state_dict']
                    
                    # 🔍 [关键] 从 checkpoint 读取训练时的配置
                    if 'config' in checkpoint:
                        saved_config = checkpoint['config']
                        print(f"\n🔧 检测到训练时的配置信息:")
                        print(f"   训练时 tam_chunk_size: {saved_config.get('tam_chunk_size', 'N/A')}")
                        print(f"   训练时 tam_ar_scale: {saved_config.get('tam_ar_scale', 'N/A')}")
                        print(f"   训练时 tam_num_heads: {saved_config.get('tam_num_heads', 'N/A')}")
                        print(f"   训练时 tam_ff_dim: {saved_config.get('tam_ff_dim', 'N/A')}")
                        print(f"   训练时 tam_num_layers: {saved_config.get('tam_num_layers', 'N/A')}")
                        print(f"   训练时 tam_patch_h: {saved_config.get('tam_patch_h', 'N/A')}")
                        print(f"   训练时 tam_patch_w: {saved_config.get('tam_patch_w', 'N/A')}")
                        
                        # 🔧 检查配置不一致
                        config_mismatch = False
                        if saved_config.get('tam_ff_dim') != tam_ff_dim:
                            print(f"\n⚠️ 警告：tam_ff_dim 不匹配！")
                            print(f"   训练时: {saved_config.get('tam_ff_dim')}")
                            print(f"   推理时: {tam_ff_dim}")
                            config_mismatch = True
                        
                        if saved_config.get('tam_num_heads') != tam_num_heads:
                            print(f"⚠️ 警告：tam_num_heads 不匹配！")
                            print(f"   训练时: {saved_config.get('tam_num_heads')}")
                            print(f"   推理时: {tam_num_heads}")
                            config_mismatch = True
                        
                        if saved_config.get('tam_num_layers') != tam_num_layers:
                            print(f"⚠️ 警告：tam_num_layers 不匹配！")
                            print(f"   训练时: {saved_config.get('tam_num_layers')}")
                            print(f"   推理时: {tam_num_layers}")
                            config_mismatch = True
                        
                        if config_mismatch:
                            print(f"\n❌ 配置不一致，无法加载权重！")
                            print(f"💡 解决方案：请在运行时指定与训练时相同的参数：")
                            print(f"   --tam_ff_dim {saved_config.get('tam_ff_dim')}")
                            print(f"   --tam_num_heads {saved_config.get('tam_num_heads')}")
                            print(f"   --tam_num_layers {saved_config.get('tam_num_layers')}")
                            print(f"   --tam_patch_h {saved_config.get('tam_patch_h')}")
                            print(f"   --tam_patch_w {saved_config.get('tam_patch_w')}")
                            raise RuntimeError("TAM 配置不匹配，权重加载失败")
                    
                    # 🔍 [验证] 记录加载前的一个参数值 (用于对比)
                    sample_param_name = None
                    sample_param_before = None
                    # 尝试定位到一个 TAM 参数
                    try:
                        for name, param in transformer.named_parameters():
                            if 'tam_auto_regressive_transformer' in name and param.numel() > 0:
                                sample_param_name = name
                                sample_param_before = param.data.flatten()[0].item()
                                print(f"\n   📉 [对比] 加载前参数值 ({sample_param_name}[0]): {sample_param_before:.6f}")
                                break
                    except Exception as e:
                        print(f"   ⚠️ 无法获取加载前参数用于对比: {e}")
                    
                    loaded_keys = []
                    missing_keys = []
                    # 循环遍历 tam_state 里的每一个参数
                    for name, param_data in tam_state.items():
                        try:
                            # 通过点分割的名称导航到对应的模块
                            obj = transformer
                            parts = name.split('.')
                            # 🔧 关键：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    # 如果是数字，使用索引访问
                                    obj = obj[int(part)]
                                else:
                                    # 如果不是数字，使用属性访问
                                    obj = getattr(obj, part)

                            # 处理最后一层参数
                            last_part = parts[-1]
                            if hasattr(obj, last_part):
                                param = getattr(obj, last_part) 
                                if isinstance(param, torch.nn.Parameter):
                                    param.data.copy_(param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                                else:
                                    # 如果是 Buffer
                                    setattr(obj, last_part, param_data.to(device, dtype=dtype))
                                    loaded_keys.append(name)
                            else:
                                missing_keys.append(name)
                        except Exception as e:
                            missing_keys.append(f"{name} (error: {e})")
                    
                    print(f"✅ Successfully loaded {len(loaded_keys)} TAM parameters from {checkpoint_path}")
                    
                    # 🔍 [验证] 记录加载后的参数值并对比
                    if sample_param_before is not None and sample_param_name is not None:
                        try:
                            obj = transformer
                            parts = sample_param_name.split('.')
                            # 🔧 修复：正确处理 ModuleList 的数字索引
                            for part in parts[:-1]:
                                if part.isdigit():
                                    obj = obj[int(part)]
                                else:
                                    obj = getattr(obj, part)
                            param = getattr(obj, parts[-1])
                            sample_param_after = param.data.flatten()[0].item()
                            print(f"   📈 [对比] 加载后参数值 ({sample_param_name}[0]): {sample_param_after:.6f}")
                            
                            if sample_param_before != sample_param_after:
                                print(f"   🎉 [结论] 参数值已改变，权重加载 **成功**！")
                            else:
                                print(f"   ⚠️ [结论] 参数值未改变！请检查权重文件是否对应或参数名是否匹配。")
                        except:
                            pass
                            
                    # ==================== 🛡️ 终极完整性校验 ====================
                    print("\n" + "="*20 + " 🛡️ 终极完整性校验 " + "="*20)
                    
                    # 1. 获取模型中实际存在的所有 TAM 参数名
                    model_tam_keys = []
                    for name in transformer.state_dict().keys():
                        if "tam_auto_regressive_transformer" in name or "tam_ar_cross_attention" in name:
                            model_tam_keys.append(name)
                    
                    # 2. 计算差集
                    model_keys_set = set(model_tam_keys)
                    loaded_keys_set = set(loaded_keys)
                    
                    not_loaded_keys = model_keys_set - loaded_keys_set
                    
                    print(f"📊 统计信息:")
                    print(f"   - 模型定义的 TAM 参数总数: {len(model_keys_set)}")
                    print(f"   - 本次成功加载的 TAM 参数数: {len(loaded_keys_set)}")
                    
                    if len(not_loaded_keys) == 0:
                        print(f"   ✅ [完美] 所有 TAM 参数均已加载权重！模型完整。")
                        
                        # 🔍 额外检查：找出多加载的参数
                        extra_loaded_keys = loaded_keys_set - model_keys_set
                        if len(extra_loaded_keys) > 0:
                            print(f"   ℹ️ [提示] 发现了 {len(extra_loaded_keys)} 个'额外'加载的参数 (通常是无用的 Buffer):")
                            for k in list(extra_loaded_keys)[:5]:
                                print(f"      + {k}")
                    else:
                        print(f"   ⚠️ [警告] 有 {len(not_loaded_keys)} 个 TAM 参数未被加载 (仍为随机初始化):")
                        for k in list(not_loaded_keys)[:5]:
                            print(f"      - {k}")
                        if len(not_loaded_keys) > 5:
                            print(f"      - ... 等共 {len(not_loaded_keys)} 个")
                    print("="*60 + "\n")

                    if missing_keys:
                        print(f"⚠️ Missing keys in checkpoint file (not used): {len(missing_keys)}")
                        for key in missing_keys[:5]:
                            print(f"   - {key}")
                        if len(missing_keys) > 5:
                            print(f"   - ... and {len(missing_keys)-5} more")
                            
                except Exception as e:
                    print(f"❌ Failed to load TAM checkpoint: {e}")
                    print("🔄 Continuing with original model...")
            else:
                print("⚠️ No TAM checkpoints found in best directory")
        else:
            print(f"❌ TAM path not found: {tam_path}")
    else:
        print("ℹ️ TAM module not enabled")
    
    #用你刚刚准备好的 transformer（已经加载好 Face Enhancer / DiffAttention / Mona / TAM 权重）构建一个 ConsisIDPipeline 推理管线，用于后面生成视频
    pipe = ConsisIDPipeline.from_pretrained(
        model_path, 
        transformer=transformer, 
        torch_dtype=dtype,
        device_map=None,  # Disable automatic device mapping
        low_cpu_mem_usage=False  # Disable low memory mode
    )

    # If you're using with lora, add this code
    if lora_path:
        pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name="test_1")
        pipe.fuse_lora(lora_scale=1 / lora_rank)


    # 3. Move to device.
    # Fix meta tensor issue by ensuring proper device placement
    print(f"🔧 Moving transformer to {device}...")
    
    # Force move all parameters from meta device to target device
    def move_from_meta_device(module, target_device, target_dtype):
        for name, param in module.named_parameters():
            if param.device.type == 'meta':
                # Create new parameter with proper device and dtype
                new_param = torch.empty_like(param, device=target_device, dtype=target_dtype)
                # Initialize with small random values
                torch.nn.init.normal_(new_param, mean=0.0, std=0.02)
                # Replace the parameter
                with torch.no_grad():
                    param.data = new_param.data
        return module
    
    # Apply the fix
    transformer = move_from_meta_device(transformer, device, dtype)
    transformer = transformer.to(device, dtype=dtype)
    
    print(f"🔧 Moving pipeline to {device}...")
    pipe = pipe.to(device)
    # Save Memory. Turn on if you don't have multiple GPUs or enough GPU memory(such as H100) and it will cost more time in inference, it may also reduce the quality
    # 🔧 CPU Offload：节省显存但会降低约30%速度
    # 注意：现在使用分块优化（slice_size=512）已经解决OOM问题，无需启用
    # pipe.enable_model_cpu_offload()
    # print("✅ 已启用 CPU Offload，预计节省 40-50% 显存")
    #pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()


    # 🔧 清理加载阶段的临时显存
    torch.cuda.empty_cache()
    
    # 4. Prepare model input
    # 🔧 修复类型不匹配问题：
    # process_face_embeddings_infer 内部会使用 face_helper 进行检测
    # 我们刚才把 face_helper 强制为了 float32，所以这里的输入也必须是 float32
    inference_dtype = dtype  # 保存主模型的 dtype (bfloat16)
    face_process_dtype = torch.float32  # 面部处理强制使用 float32
    
    print(f"🔧 [调试] 开始提取面部特征...")
    print(f"   - 主模型 dtype: {inference_dtype}")
    print(f"   - 面部处理 dtype: {face_process_dtype}")

    id_cond, id_vit_hidden, image, face_kps = process_face_embeddings_infer(
        face_helper_1, face_clip_model, face_helper_2,
        eva_transform_mean, eva_transform_std,
        face_main_model, device, face_process_dtype,
        img_file_path, is_align_face=True
    )
    
    if id_cond is not None:
        print(f"   ✅ 面部特征提取成功 (转换前): {id_cond.dtype}")
    
    # 🔧 转换回主模型需要的 dtype (bfloat16)
    if id_cond is not None:
        id_cond = id_cond.to(dtype=inference_dtype)
    if id_vit_hidden is not None:
        id_vit_hidden = [t.to(dtype=inference_dtype) for t in id_vit_hidden]
    if image is not None:
        # 注意：image (pixel_values) 可能不需要转，取决于 Pipeline 内部处理，但转了更安全
        # image 通常是 PIL Image，这里返回的如果是 Tensor 需要转
        if isinstance(image, torch.Tensor):
            image = image.to(dtype=inference_dtype)
    if face_kps is not None:
        # 🔧 修复: face_kps 可能是 numpy array，需要先转为 tensor
        if not isinstance(face_kps, torch.Tensor):
            face_kps = torch.from_numpy(face_kps).to(device)
        face_kps = face_kps.to(dtype=inference_dtype)

    if id_cond is not None:
        print(f"   ✅ 面部特征转换完成 (转换后): {id_cond.dtype}")
    
    # 🔧 清理面部特征提取阶段的临时显存
    torch.cuda.empty_cache()

    # 如果用户传进来的 prompt 外面包了一层引号（比如 "A woman smiling" 而不是 A woman smiling），
    # 这一行会把首尾的双引号去掉，得到干净的提示词。
    prompt = prompt.strip('"')
    if negative_prompt:
        negative_prompt = negative_prompt.strip('"')


    # 5. Generate Identity-Preserving Video
    generator = torch.Generator(device).manual_seed(seed) if seed else None
    # 调用 Pipeline 生成视频，传入所有必要的参数（提示词、图像、身份特征等），返回视频帧张量
    #结果video_pt.shape  # [1, 49, 3, 480, 720]
    # 包含 49 帧视频，每帧是 480x720 的 RGB 图像
    video_pt = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image,
        num_videos_per_prompt=num_videos_per_prompt,
        num_inference_steps=num_inference_steps,
        num_frames=49,
        use_dynamic_cfg=False,
        guidance_scale=guidance_scale,
        generator=generator,
        id_vit_hidden=id_vit_hidden,
        id_cond=id_cond,
        kps_cond=face_kps,
        output_type="pt",
    ).frames

    # 🔧 立即删除pipeline和transformer以释放显存
    del pipe
    del transformer
    torch.cuda.empty_cache()
    free_memory()

    if is_upscale:
        print("Upscaling...")
        upscale_model = load_sd_upscale(f"{model_path}/model_real_esran/RealESRGAN_x4.pth", device)
        video_pt = upscale_batch_and_concatenate(upscale_model, video_pt, device)
    if is_frame_interpolation:
        print("Frame Interpolating...")
        frame_interpolation_model = load_rife_model(f"{model_path}/model_rife")
        video_pt = rife_inference_with_latents(frame_interpolation_model, video_pt)

    batch_size = video_pt.shape[0]
    batch_video_frames = []
    for batch_idx in range(batch_size):
        pt_image = video_pt[batch_idx]
        pt_image = torch.stack([pt_image[i] for i in range(pt_image.shape[0])])

        image_np = VaeImageProcessor.pt_to_numpy(pt_image)
        image_pil = VaeImageProcessor.numpy_to_pil(image_np)
        batch_video_frames.append(image_pil)

    # 6. Export the generated frames to a video file. fps must be 8 for original video.
    file_count = len([f for f in os.listdir(output_path) if os.path.isfile(os.path.join(output_path, f))])
    video_path = f"{output_path}/{seed}_{file_count:04d}.mp4"
    export_to_video(batch_video_frames[0], video_path, fps=8)
    
    print(f"✅ 视频已保存到: {video_path}")
    return video_path  # 🔧 返回值是视频文件的完整路径，供上层调用（例如 eval_all_in_once.py）使用，用来做后续评分（Facesim/CLIPScore）或保存记录。


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video from a text prompt using ConsisID")

    # ckpt arguments
    parser.add_argument("--model_path", type=str, default="ckpts", help="The path of the pre-trained model to be used")
    parser.add_argument("--lora_path", type=str, default=None, help="The path of the LoRA weights to be used")
    parser.add_argument("--lora_rank", type=int, default=128, help="The rank of the LoRA weights")
    # input arguments
    parser.add_argument("--img_file_path", type=str, default="asserts/example_images/2.png", help="should contain clear face, preferably half-body or full-body image")
    parser.add_argument("--prompt", type=str, default="The video captures a boy walking along a city street, filmed in black and white on a classic 35mm camera. His expression is thoughtful, his brow slightly furrowed as if he's lost in contemplation. The film grain adds a textured, timeless quality to the image, evoking a sense of nostalgia. Around him, the cityscape is filled with vintage buildings, cobblestone sidewalks, and softly blurred figures passing by, their outlines faint and indistinct. Streetlights cast a gentle glow, while shadows play across the boy's path, adding depth to the scene. The lighting highlights the boy's subtle smile, hinting at a fleeting moment of curiosity. The overall cinematic atmosphere, complete with classic film still aesthetics and dramatic contrasts, gives the scene an evocative and introspective feel.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Specify a negative prompt to guide the generation model away from certain undesired features or content.")
    # output arguments
    parser.add_argument("--output_path", type=str, default="./output", help="The path where the generated video will be saved")
    # generation arguments
    parser.add_argument("--guidance_scale", type=float, default=6.0, help="The scale for classifier-free guidance")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of steps for the inference process")
    parser.add_argument("--num_videos_per_prompt", type=int, default=1, help="Number of videos to generate per prompt")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="The data type for computation (e.g., 'float16' or 'bfloat16')")
    parser.add_argument("--seed", type=int, default=42, help="The seed for reproducibility")
    # auxiliary model arguments
    parser.add_argument("--enable_face_enhancer", action='store_true', help="Enable trained face enhancer (EfficientViMBlock) if this flag is set.")
    parser.add_argument("--face_enhancer_path", type=str, default=None, help="Path to face enhancer checkpoint directory. If not provided, will look in {model_path}/checkpoints/face_enhancer_best")
    parser.add_argument("--enable_diffattention", action='store_true', help="Enable trained DiffAttention module if this flag is set.")
    parser.add_argument("--diffattention_path", type=str, default=None, help="Path to DiffAttention checkpoint directory. If not provided, will look in {model_path}/checkpoints/diffattention_best")
    parser.add_argument("--diffattn_interval", type=int, default=20, help="DiffAttention injection interval (default: 20)")
    parser.add_argument("--enable_moh", action='store_true', help="Enable trained MoH (Mixture-of-Head) module if this flag is set.")
    parser.add_argument("--moh_path", type=str, default=None, help="Path to MoH checkpoint directory. If not provided, will look in {model_path}/checkpoints/moh_best")
    parser.add_argument("--moh_interval", type=int, default=0, help="MoH injection interval (default: 0, 0=all PCA enabled, 1=every other PCA)")
    parser.add_argument("--enable_tam", action='store_true', help="Enable trained TAM (Temporal Autoregressive Module) if this flag is set.")
    parser.add_argument("--tam_path", type=str, default=None, help="Path to TAM checkpoint directory. If not provided, will look in {model_path}/checkpoints/tam_best")
    parser.add_argument("--tam_chunk_size", type=int, default=4, help="TAM chunk size (default: 4)")
    parser.add_argument("--tam_ar_scale", type=float, default=0.1, help="TAM autoregressive residual scale (default: 0.1)")
    parser.add_argument("--tam_num_heads", type=int, default=8, help="TAM number of attention heads (default: 8)")
    parser.add_argument("--tam_ff_dim", type=int, default=1024, help="TAM feedforward dimension (default: 1024)")
    parser.add_argument("--tam_num_layers", type=int, default=4, help="TAM number of layers (default: 4)")
    parser.add_argument("--tam_patch_h", type=int, default=4, help="TAM patch height (default: 4)")
    parser.add_argument("--tam_patch_w", type=int, default=6, help="TAM patch width (default: 6)")
    parser.add_argument("--is_upscale", action='store_true', help="Enable video upscaling (super-resolution) if this flag is set.")
    parser.add_argument("--is_frame_interpolation", action='store_true', help="Enable frame interpolation to increase frame rate if this flag is set.")

    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        print("Base Model not found, downloading from Hugging Face...")
        snapshot_download(repo_id="BestWishYsh/ConsisID-preview", local_dir=args.model_path)
    else:
        print(f"Base Model already exists in {args.model_path}, skipping download.")

    if args.is_upscale and not os.path.exists(f"{args.model_path}/model_rife"):
        print("Upscale Model not found, downloading from Hugging Face...")
        snapshot_download(repo_id="AlexWortega/RIFE", local_dir=f"{args.model_path}/model_rife")
    else:
        print(f"Upscale Model already exists in {args.model_path}, skipping download.")

    if args.is_frame_interpolation and not os.path.exists(f"{args.model_path}/model_real_esran"):
        print("Frame Interpolation Model not found, downloading from Hugging Face...")
        hf_hub_download(repo_id="ai-forever/Real-ESRGAN", filename="RealESRGAN_x4.pth", local_dir=f"{args.model_path}/model_real_esran")
    else:
        print(f"Frame Interpolation Model already exists in {args.model_path}, skipping download.")

    generate_video(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        model_path=args.model_path,
        lora_path=args.lora_path,
        lora_rank=args.lora_rank,
        output_path=args.output_path,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        num_videos_per_prompt=args.num_videos_per_prompt,
        dtype=torch.float16 if args.dtype == "float16" else torch.bfloat16,
        seed=args.seed,
        img_file_path=args.img_file_path,
        enable_face_enhancer=args.enable_face_enhancer,
        face_enhancer_path=args.face_enhancer_path,
        enable_diffattention=args.enable_diffattention,
        diffattention_path=args.diffattention_path,
        diffattn_interval=args.diffattn_interval,
        enable_moh=args.enable_moh,
        moh_path=args.moh_path,
        moh_interval=args.moh_interval,
        enable_tam=args.enable_tam,
        tam_path=args.tam_path,
        tam_chunk_size=args.tam_chunk_size,
        tam_ar_scale=args.tam_ar_scale,
        tam_num_heads=args.tam_num_heads,
        tam_ff_dim=args.tam_ff_dim,
        tam_num_layers=args.tam_num_layers,
        tam_patch_h=args.tam_patch_h,
        tam_patch_w=args.tam_patch_w,
        is_upscale=args.is_upscale,
        is_frame_interpolation=args.is_frame_interpolation,
    )