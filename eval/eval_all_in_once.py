# Based on ConsisID (https://github.com/PKU-YuanGroup/ConsisID), modified for DifferID.

import sys
import os
import gc
import argparse
import glob

# 🔧 修复模块导入 - 动态添加上级目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
from huggingface_hub import snapshot_download

import pandas as pd
from natsort import natsorted
import statistics

# 现在可以导入上级目录的模块了
from infer import generate_video
from get_facesim_fid import get_facesim_fid
from get_clipscore import get_clipscore


def main(args):
    # 🔧 服务器环境适配 - 修复路径逻辑
    print(f"📂 评估数据路径: {args.eval_data_path}")
    print(f"🎯 模型权重路径: {args.model_path}")
    print(f"📁 输出路径: {args.output_path}")
    
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path, exist_ok=True)
    
    # Open video_caption_eval_old.csv
    csv_path = os.path.join(args.eval_data_path, "video_caption_eval_old.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ CSV文件不存在: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"📋 加载评估数据: {df.shape[0]} 条记录")
    
    # 🚨 修复face_images路径 - 服务器上直接在data目录下
    img_dir = os.path.join(args.eval_data_path, "face_images")
    if not os.path.exists(img_dir):
        raise FileNotFoundError(f"❌ 面部图像目录不存在: {img_dir}")
    print(f"🖼️  面部图像目录: {img_dir}")

    # 📋 加载现有进度 (output_scores.csv)
    output_path_dict = []
    cur_score_dict = []
    arc_score_dict = []
    fid_score_dict = []
    clip_score_dict = []
    
    completed_paths = set()
    output_scores_file = os.path.join(args.output_path, "output_scores.csv")
    
    #如果文件存在，说明之前有评估记录，需要加载这些记录
    if os.path.exists(output_scores_file):
        print(f"\n📋 发现现有结果文件: {output_scores_file}，正在加载...")
        try:
            #读取之前保存的结果 CSV 文件
            df_history = pd.read_csv(output_scores_file)
            # CSV 可能包含汇总行（如 "Average"），需要过滤掉，只保留实际样本记录
            df_history = df_history[df_history['output_path'] != 'Average']
            #提取 CSV 中的数据列，转换为列表，以便后续使用
            output_path_dict = df_history['output_path'].tolist()
            cur_score_dict = df_history['cur_score'].tolist()
            arc_score_dict = df_history['arc_score'].tolist()
            fid_score_dict = df_history['fid_score'].tolist()
            clip_score_dict = df_history['clip_score'].tolist()
            #将已完成的输出路径转为集合，用于快速判断是否已处理过某个样本
            completed_paths = set(output_path_dict)
            print(f"✅ 已加载 {len(completed_paths)} 条现有记录，将跳过这些样本")
        except Exception as e:
             print(f"⚠️ 加载现有结果失败: {e}")

    # 🔍 过滤并验证图像文件
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    image_files = []
    
    #遍历列出目录中的所有文件和文件夹，检查图片格式
    for file_name in os.listdir(img_dir):
        # 过滤非图片文件（如.ipynb, .txt等）只处理图片文件
        if any(file_name.lower().endswith(ext) for ext in valid_extensions):
            # 检查文件名格式是否正确（应以数字开头）如果正确，则将文件名添加到 image_files 列表中
            try:
                first_part = file_name.split('_')[0]
                int(first_part)  # 尝试转换为整数
                image_files.append(file_name)
            except (ValueError, IndexError):
                print(f"⚠️  跳过无效文件名: {file_name} (期望格式: X_name.ext)")
        else:
            # print(f"🚫 跳过非图片文件: {file_name}")
            pass
    
    if not image_files:
        raise ValueError(f"❌ 在 {img_dir} 中没有找到有效的图像文件")
    
    print(f"🖼️  找到 {len(image_files)} 个有效图像文件")
    
    # 🔍 构建任务列表，通过遍历图像文件和 CSV 的每一行，生成所有组合。
    all_samples = []
    # 外层：遍历每个图像文件
    #natsorted()：自然排序（例如：["1.jpg", "2.jpg", "10.jpg"]
    for img_name in natsorted(image_files):
        img_file_path = os.path.join(img_dir, img_name) #"data/face_images/001_face_woman.jpg"
        img_idx = int(img_name.split("_")[0]) # 从文件名提取图像索引，"001_face_woman.jpg" → img_idx = 1
        
        # 内层：遍历 CSV 中的每一行
        for idx in range(df.shape[0]):
            df_index = df.loc[idx, "index"]
            df_Class = df.loc[idx, "Class"]
            
            # 根据图像文件名确定性别标记，"001_face_woman.jpg" → gender_token = "woman"
            if "woman" in img_name:
                gender_token = "woman"
            elif "man" in img_name and "woman" not in img_name:
                gender_token = "man"
            else:
                gender_token = df_Class
            
            # 替换 prompt 模板中的占位符，"{class_token}" → gender_token
            # df.loc[] 是 pandas DataFrame 的基于标签的索引方法，用于按行和列的位置或名称访问数据
            df_Refined_man = df.loc[idx, "Refined_man"].replace("{class_token}", gender_token)
            df_Refined_woman = df.loc[idx, "Refined_woman"].replace("{class_token}", gender_token)
            prompt = df_Refined_woman if "woman" in img_name else df_Refined_man #根据图像性别选择 prompt
            
            # 🔧 文件夹路径：./output/img_name--df_index-->"./output/001_face_woman.jpg--0"
            sample_output_path = os.path.join(args.output_path, f"{img_name}--{df_index}")
            
            all_samples.append({
                'img_name': img_name,
                'img_idx': img_idx,
                'img_file_path': img_file_path,
                'df_index': df_index,
                'prompt': prompt,
                'output_path': sample_output_path,
                # 'video_path' will be determined dynamically
            })
    
    print(f"📋 总样本数: {len(all_samples)}")
    
    # 🚀 从all_samples中拿出一个个任务，开始处理
    for i, sample in enumerate(all_samples):
        sample_output_path = sample['output_path']
        
        print("\n" + "="*80)
        print(f"🔧 处理样本 [{i+1}/{len(all_samples)}]")
        print(f"   图像: {sample['img_name']}")
        print(f"   索引: {sample['df_index']}")
        print(f"   文件夹: {sample_output_path}")
        
        # 1. 检查是否在CSV中已完成
        if sample_output_path in completed_paths:
            print(f"✅ 该样本已在 output_scores.csv 中记录，跳过")
            continue
            
        # 2. 检查文件夹是否存在视频
        # 如果CSV没记录，但视频可能已经生成了
        video_path = None
        # 检查sample_output_path样本输出目录文件夹是否存在，如果存在，则查找 .mp4 文件
        if os.path.exists(sample_output_path):
            # 查找文件夹中所有 .mp4 文件
            mp4_files = glob.glob(os.path.join(sample_output_path, "*.mp4"))
            # 检查是否找到 .mp4 文件
            if mp4_files:
                # 取第一个找到的正常大小的mp4视频
                for f in mp4_files:
                    if os.path.getsize(f) > 50 * 1024: # > 50KB
                        video_path = f # 保存第一个有效视频的路径
                        break
        
        if video_path:
            print(f"⏩ 视频文件已存在: {video_path}，跳过生成，直接评分")
        else:
            # 3. 生成视频
            print(f"🎯 开始生成视频...")
            print(f"   提示词: {sample['prompt'][:80]}...")
            
            # 确保目录存在
            os.makedirs(sample_output_path, exist_ok=True)
            
            # infer.py 的 generate_video 接受 output_path 作为目录
            # 它会生成 {seed}_{count}.mp4 在该目录下
            try:
                video_path = generate_video(
                    prompt=sample['prompt'],
                    model_path=args.model_path,
                    lora_path=args.lora_path,
                    lora_rank=args.lora_rank,
                    output_path=sample_output_path, # 视频输出的目录路径（不是文件路径，是文件夹）
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    num_videos_per_prompt=args.num_videos_per_prompt,
                    dtype=torch.float16 if args.dtype == "float16" else torch.bfloat16,
                    seed=args.seed,
                    img_file_path=sample['img_file_path'],  # "data/face_images/001_face_woman.jpg"
                    enable_face_enhancer=args.enable_face_enhancer,
                    face_enhancer_path=args.face_enhancer_path, #默认 ./checkpoints/face_enhancer_best 目录
                    enable_diffattention=args.enable_diffattention,  # 🔧 新增：DiffAttention开关
                    diffattention_path=args.diffattention_path,      # 🔧 新增：DiffAttention权重路径
                    diffattn_interval=args.diffattn_interval,        # 🔧 新增：DiffAttention注入间隔
                    enable_moh=args.enable_moh,                      # 🔧 新增：MoH开关
                    moh_path=args.moh_path,                          # 🔧 新增：MoH权重路径
                    moh_interval=args.moh_interval,                  # 🔧 新增：MoH注入间隔
                    enable_mona=args.enable_mona,                    # 🔧 新增：Mona开关
                    mona_path=args.mona_path,                        # 🔧 新增：Mona权重路径
                    enable_sparse_video_attn=args.enable_sparse_video_attn,  # 🔧 新增：SparseVideoAttention开关
                    sparse_video_attn_path=args.sparse_video_attn_path,      # 🔧 新增：SparseVideoAttention权重路径
                    sparse_interval=args.sparse_interval,                      # 🔧 新增：SparseVideoAttention注入间隔
                    sparse_k1=args.sparse_k1,                                  # 🔧 新增：SparseVideoAttention k1参数
                    sparse_k2=args.sparse_k2,                                  # 🔧 新增：SparseVideoAttention k2参数
                    enable_tam=args.enable_tam,                      # 🔧 新增：TAM开关
                    tam_path=args.tam_path,                          # 🔧 新增：TAM权重路径
                    tam_chunk_size=args.tam_chunk_size,              # 🔧 新增：TAM chunk大小
                    tam_ar_scale=args.tam_ar_scale,                  # 🔧 新增：TAM自回归残差系数
                    tam_num_heads=args.tam_num_heads,                # 🔧 新增：TAM注意力头数
                    tam_ff_dim=args.tam_ff_dim,                      # 🔧 新增：TAM前馈维度
                    tam_num_layers=args.tam_num_layers,              # 🔧 新增：TAM层数
                    tam_patch_h=args.tam_patch_h,                    # 🔧 新增：TAM patch高度
                    tam_patch_w=args.tam_patch_w,                    # 🔧 新增：TAM patch宽度
                )
                print(f"✅ 视频生成完成: {video_path}")
                
            except Exception as e:
                print(f"❌ 视频生成失败: {e}")
                continue

        # 验证视频文件
        if not video_path or not os.path.exists(video_path):
            print(f"❌ 错误: 无法找到有效视频文件，跳过评分")
            continue

        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # 4. 计算评分
        # 评分文件保存在视频同一目录下，以视频文件名作为前缀
        facesim_result_path = f"{video_path}_facesim_fid_score.txt"
        clip_result_path = f"{video_path}_clipscore.txt"
        
        # 面部评分
        cur_score = arc_score = fid_score = 0.0
        
        # 检查是否已有评分文件
        if os.path.exists(facesim_result_path):
             print(f"📊 发现已有面部评分文件，读取中...")
             try:
                 import re
                 with open(facesim_result_path, 'r') as f:
                    content = f.read().strip()
                    cur_match = re.search(r"cur_score:\s*([\d\.]+)", content)
                    arc_match = re.search(r"arc_score:\s*([\d\.]+)", content)
                    fid_match = re.search(r"fid_score:\s*([\d\.]+)", content)
                    if cur_match and arc_match and fid_match:
                        cur_score = float(cur_match.group(1))
                        arc_score = float(arc_match.group(1))
                        fid_score = float(fid_match.group(1))
                        print(f"✅ 读取成功: cur={cur_score:.4f}, arc={arc_score:.4f}, fid={fid_score:.4f}")
                    else:
                        raise ValueError("格式不匹配")
             except Exception as e:
                 print(f"⚠️ 读取面部评分失败，重新计算: {e}")
                 os.remove(facesim_result_path) # 删除损坏文件

        if cur_score == 0.0 and arc_score == 0.0: # 如果没读到或需要重算
            print(f"📊 计算面部相似度和FID分数...")
            try:
                cur_score, arc_score, fid_score = get_facesim_fid(
                    device="cuda",
                    model_path=args.model_path,
                    video_path=video_path,
                    image_path=sample['img_file_path'],
                    results_file_path=facesim_result_path,
                )
                print(f"✅ 面部评分: cur={cur_score:.4f}, arc={arc_score:.4f}, fid={fid_score:.4f}")
            except Exception as e:
                print(f"❌ 面部评分失败: {e}")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # CLIP评分
        clip_score = 0.0
        if os.path.exists(clip_result_path):
             print(f"📊 发现已有CLIP评分文件，读取中...")
             try:
                 import re
                 with open(clip_result_path, 'r') as f:
                    content = f.read().strip()
                    clip_match = re.search(r"([\d\.]+)", content)
                    if clip_match:
                        clip_score = float(clip_match.group(1))
                        print(f"✅ 读取成功: clip={clip_score:.4f}")
             except:
                 pass

        if clip_score == 0.0:
            print(f"📊 计算CLIP分数...")
            try:
                clip_score = get_clipscore(
                    device="cuda",
                    model_path=f"{args.model_path}/data_process/clip-vit-base-patch32",
                    prompt=sample['prompt'],
                    video_file_path=video_path,
                    results_file_path=clip_result_path,
                )
                print(f"✅ CLIP评分: {clip_score:.4f}")
            except Exception as e:
                print(f"❌ CLIP评分失败: {e}")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # 5. 记录结果到内存列表
        output_path_dict.append(sample_output_path)
        cur_score_dict.append(cur_score)
        arc_score_dict.append(arc_score)
        fid_score_dict.append(fid_score)
        clip_score_dict.append(clip_score)
        completed_paths.add(sample_output_path)
        
        # 6. 实时保存 CSV (防止中断丢失)
        # 先保存一份不带Average的
        try:
            df_current = pd.DataFrame({
                "output_path": output_path_dict,
                "cur_score": cur_score_dict,
                "arc_score": arc_score_dict,
                "fid_score": fid_score_dict,
                "clip_score": clip_score_dict,
            })
            df_current.to_csv(output_scores_file, index=False)
            print(f"💾 进度已保存到 CSV")
        except Exception as e:
            print(f"⚠️ 保存 CSV 失败: {e}")

    # 🎯 计算并显示最终平均分数
    if cur_score_dict:  # 确保有数据
        avg_cur = statistics.mean(cur_score_dict)
        avg_arc = statistics.mean(arc_score_dict) 
        avg_fid = statistics.mean(fid_score_dict)
        avg_clip = statistics.mean(clip_score_dict)
        
        print(f"\n" + "="*60)
        print(f"🏆 最终评估结果汇总")
        print(f"="*60)
        print(f"📊 总样本数: {len(cur_score_dict)} 个视频")
        print(f"🎯 CurricularFace 平均分: {avg_cur:.4f}")
        print(f"🎯 ArcFace 平均分: {avg_arc:.4f}")
        print(f"🎯 FID 平均分: {avg_fid:.4f}")
        print(f"🎯 CLIP 平均分: {avg_clip:.4f}")
        print(f"="*60)
        
        # 添加到结果列表 (只在最后保存时添加Average行)
        output_path_dict.append("Average")
        cur_score_dict.append(avg_cur)
        arc_score_dict.append(avg_arc)
        fid_score_dict.append(avg_fid)
        clip_score_dict.append(avg_clip)
        
        # Save final scores to csv
        df_output = pd.DataFrame(
            {
                "output_path": output_path_dict,
                "cur_score": cur_score_dict,
                "arc_score": arc_score_dict,
                "fid_score": fid_score_dict,
                "clip_score": clip_score_dict,
            }
        )
        df_output.to_csv(output_scores_file, index=False)
        print(f"📄 最终详细结果已保存到: {output_scores_file}")
    else:
        print("\n❌ 没有成功处理任何视频，无法计算平均分数")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eval your custom model.")

    # ckpt arguments
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="The path of the pre-trained model to be used",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="The path of the LoRA weights to be used",
    )
    parser.add_argument(
        "--lora_rank", type=int, default=128, help="The rank of the LoRA weights"
    )
    # input arguments
    parser.add_argument(
        "--eval_data_path", 
        type=str, 
        default=None,
        help="Path to evaluation data containing video_caption_eval_old.csv and face_images"
    )
    # output arguments
    parser.add_argument(
        "--output_path",
        type=str,
        default="./output",
        help="The path where the generated video will be saved",
    )
    # generation arguments
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=6.0,
        help="The scale for classifier-free guidance",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,  # 🔧 增加默认推理步数，确保视频质量
        help="Number of steps for the inference process (minimum 25 recommended for face detection)",
    )
    parser.add_argument(
        "--num_videos_per_prompt",
        type=int,
        default=1,
        help="Number of videos to generate per prompt",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        help="The data type for computation (e.g., 'float16' or 'bfloat16')",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="The seed for reproducibility"
    )
    # 🔧 新增参数 - 支持用户自定义Face Enhancer
    parser.add_argument(
        "--enable_face_enhancer", 
        action='store_true', # 只要在命令行加了这个参数，值就是 True；不加就是 False
        help="Enable trained face enhancer (EfficientViMBlock) if this flag is set."
    )
    parser.add_argument(
        "--face_enhancer_path", 
        type=str, 
        default=None,
        help="Path to face enhancer checkpoint directory."
    )
    # 🔧 新增参数 - 支持用户自定义DiffAttention
    parser.add_argument(
        "--enable_diffattention", 
        action='store_true', # 只要在命令行加了这个参数，值就是 True；不加就是 False
        help="Enable trained DiffAttention module if this flag is set."
    )
    parser.add_argument(
        "--diffattention_path", 
        type=str, 
        default=None,
        help="Path to DiffAttention checkpoint directory."
    )
    parser.add_argument(
        "--diffattn_interval", 
        type=int, 
        default=3,
        help="DiffAttention injection interval (default: 3)."
    )
    
    # 🔧 新增：SparseVideoAttention 相关参数
    parser.add_argument(
        "--enable_sparse_video_attn", 
        action='store_true',
        help="Enable trained SparseVideoAttention module if this flag is set."
    )
    parser.add_argument(
        "--sparse_video_attn_path", 
        type=str, 
        default=None,
        help="Path to SparseVideoAttention checkpoint directory."
    )
    parser.add_argument(
        "--sparse_interval", 
        type=int, 
        default=3,
        help="SparseVideoAttention injection interval (default: 3)."
    )
    parser.add_argument(
        "--sparse_k1", 
        type=int, 
        default=2,
        help="SparseVideoAttention k1 parameter (default: 2, keep 50%%)."
    )
    parser.add_argument(
        "--sparse_k2", 
        type=int, 
        default=3,
        help="SparseVideoAttention k2 parameter (default: 3, keep 33%%)."
    )
    # 🆕 MoH 参数
    parser.add_argument(
        "--enable_moh", 
        action='store_true',
        help="Enable trained MoH (Mixture-of-Head) module if this flag is set."
    )
    parser.add_argument(
        "--moh_path", 
        type=str, 
        default=None,
        help="Path to MoH checkpoint directory."
    )
    parser.add_argument(
        "--moh_interval", 
        type=int, 
        default=0,
        help="MoH injection interval (default: 0, 0=all PCA enabled, 1=every other PCA)."
    )
    # 🆕 Mona 参数
    parser.add_argument(
        "--enable_mona", 
        action='store_true',
        help="Enable trained Mona (Multi-scale Spatial Adapter) module if this flag is set."
    )
    parser.add_argument(
        "--mona_path", 
        type=str, 
        default=None,
        help="Path to Mona checkpoint directory."
    )
    # 🆕 TAM 参数
    parser.add_argument(
        "--enable_tam", 
        action='store_true',
        help="Enable trained TAM (Temporal Autoregressive Module) if this flag is set."
    )
    parser.add_argument(
        "--tam_path", 
        type=str, 
        default=None,
        help="Path to TAM checkpoint directory."
    )
    parser.add_argument(
        "--tam_chunk_size", 
        type=int, 
        default=4,
        help="TAM chunk size (default: 4)."
    )
    parser.add_argument(
        "--tam_ar_scale", 
        type=float, 
        default=0.1,
        help="TAM autoregressive residual scale (default: 0.1)."
    )
    parser.add_argument(
        "--tam_num_heads", 
        type=int, 
        default=8,
        help="TAM number of attention heads (default: 8)."
    )
    parser.add_argument(
        "--tam_ff_dim", 
        type=int, 
        default=1024,
        help="TAM feedforward dimension (default: 1024)."
    )
    parser.add_argument(
        "--tam_num_layers", 
        type=int, 
        default=4,
        help="TAM number of layers (default: 4)."
    )
    parser.add_argument(
        "--tam_patch_h", 
        type=int, 
        default=4,
        help="TAM patch height (default: 4)."
    )
    parser.add_argument(
        "--tam_patch_w", 
        type=int, 
        default=6,
        help="TAM patch width (default: 6)."
    )

    args = parser.parse_args()
    
    # 🔧 智能路径检测 - 自动根据运行位置设置路径
    script_dir = os.path.dirname(os.path.abspath(__file__)) #获取脚本文件目录[本地项目路径]
    project_root = os.path.dirname(script_dir)  # 获取ConsisID-main 根目录
    
    # 如果用户没有指定路径，自动设置
    if args.model_path is None:
        args.model_path = os.path.join(project_root, "ckpts") #获取ckpts目录[本地项目路径]
    if args.eval_data_path is None:
        args.eval_data_path = os.path.join(project_root, "data") #获取data目录[本地项目路径]
    if args.face_enhancer_path is None:
        # 🔧 修复Face Enhancer路径 - 使用与单独运行一致的路径
        args.face_enhancer_path = os.path.join(project_root, "checkpoints", "face_enhancer_best") #获取face_enhancer_best目录[本地项目路径]
    
    if args.diffattention_path is None:
        # 🔧 DiffAttention路径 - 使用相对路径
        args.diffattention_path = os.path.join(project_root, "checkpoints", "diffattention_best")
    
    if args.sparse_video_attn_path is None:
        # 🔧 SparseVideoAttention路径 - 使用相对路径
        args.sparse_video_attn_path = os.path.join(project_root, "checkpoints", "sparse_video_best")
    
    if args.moh_path is None:
        # 🔧 MoH 路径 - 使用相对路径
        args.moh_path = os.path.join(project_root, "checkpoints", "moh_best")
    
    if args.mona_path is None:
        # 🔧 Mona 路径 - 使用相对路径
        args.mona_path = os.path.join(project_root, "checkpoints", "mona_best")
    
    if args.tam_path is None:
        # 🔧 TAM 路径 - 使用相对路径
        args.tam_path = os.path.join(project_root, "checkpoints", "tam_best")
    
    # 🔍 检查Face Enhancer权重文件
    if args.enable_face_enhancer:
        print(f"\n🔍 检查Face Enhancer权重...")
        
        # 检查是否是具体的best目录
        if os.path.basename(args.face_enhancer_path) != "face_enhancer_best":
            # 如果用户只提供了checkpoints目录，自动添加face_enhancer_best
            potential_best_path = os.path.join(args.face_enhancer_path, "face_enhancer_best")
            if os.path.exists(potential_best_path):
                args.face_enhancer_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.face_enhancer_path}")
        
        #查找权重文件
        if os.path.exists(args.face_enhancer_path):
            checkpoint_files = [f for f in os.listdir(args.face_enhancer_path) 
                              if f.startswith('face_enhancer_epoch_') and f.endswith('.pt')] #列出目录中所有以 face_enhancer_epoch_ 开头、以 .pt 结尾的文件
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个Face Enhancer权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.face_enhancer_path} 目录存在但没有找到face_enhancer_epoch_*.pt文件")
                print(f"   请确保您的Face Enhancer权重文件命名格式为: face_enhancer_epoch_X.pt")
        else:
            print(f"❌ Face Enhancer路径不存在: {args.face_enhancer_path}")
            print(f"   如果您没有训练Face Enhancer，可以去掉 --enable_face_enhancer 参数")
    
    # 🔍 检查DiffAttention权重文件
    if args.enable_diffattention:
        print(f"\n🔍 检查DiffAttention权重...")
        
        # 检查是否是具体的best目录
        if os.path.basename(args.diffattention_path) != "diffattention_best":
            # 如果用户只提供了checkpoints目录，自动添加diffattention_best
            potential_best_path = os.path.join(args.diffattention_path, "diffattention_best")
            if os.path.exists(potential_best_path):
                args.diffattention_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.diffattention_path}")
        
        #查找权重文件
        if os.path.exists(args.diffattention_path):
            checkpoint_files = [f for f in os.listdir(args.diffattention_path) 
                              if f.startswith('diffattention_epoch_') and f.endswith('.pt')] #列出目录中所有以 diffattention_epoch_ 开头、以 .pt 结尾的文件
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个DiffAttention权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.diffattention_path} 目录存在但没有找到diffattention_epoch_*.pt文件")
                print(f"   请确保您的DiffAttention权重文件命名格式为: diffattention_epoch_X.pt")
        else:
            print(f"❌ DiffAttention路径不存在: {args.diffattention_path}")
            print(f"   如果您没有训练DiffAttention，可以去掉 --enable_diffattention 参数")
    
    # 🔧 检查 SparseVideoAttention 权重
    if args.enable_sparse_video_attn:
        print(f"\n🔍 检查SparseVideoAttention权重...")
        
        # 检查是否是具体的best目录
        if os.path.basename(args.sparse_video_attn_path) != "sparse_video_best":
            # 如果用户只提供了checkpoints目录，自动添加sparse_video_best
            potential_best_path = os.path.join(args.sparse_video_attn_path, "sparse_video_best")
            if os.path.exists(potential_best_path):
                args.sparse_video_attn_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.sparse_video_attn_path}")
        
        # 查找权重文件
        if os.path.exists(args.sparse_video_attn_path):
            checkpoint_files = [f for f in os.listdir(args.sparse_video_attn_path) 
                              if f.startswith('sparse_video_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个SparseVideoAttention权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.sparse_video_attn_path} 目录存在但没有找到sparse_video_epoch_*.pt文件")
                print(f"   请确保您的SparseVideoAttention权重文件命名格式为: sparse_video_epoch_X.pt")
        else:
            print(f"❌ SparseVideoAttention路径不存在: {args.sparse_video_attn_path}")
            print(f"   如果您没有训练SparseVideoAttention，可以去掉 --enable_sparse_video_attn 参数")
    
    # 🔍 检查 MoH 权重文件
    if args.enable_moh:
        print(f"\n🔍 检查 MoH 权重...")
        
        # 检查是否是具体的 best 目录
        if os.path.basename(args.moh_path) != "moh_best":
            # 如果用户只提供了 checkpoints 目录，自动添加 moh_best
            potential_best_path = os.path.join(args.moh_path, "moh_best")
            if os.path.exists(potential_best_path):
                args.moh_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.moh_path}")
        
        # 查找权重文件
        if os.path.exists(args.moh_path):
            checkpoint_files = [f for f in os.listdir(args.moh_path) 
                              if f.startswith('moh_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个 MoH 权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.moh_path} 目录存在但没有找到 moh_epoch_*.pt 文件")
                print(f"   请确保您的 MoH 权重文件命名格式为: moh_epoch_X.pt")
        else:
            print(f"❌ MoH 路径不存在: {args.moh_path}")
            print(f"   如果您没有训练 MoH，可以去掉 --enable_moh 参数")
    
    # 🔍 检查 Mona 权重文件
    if args.enable_mona:
        print(f"\n🔍 检查 Mona 权重...")
        
        # 检查是否是具体的 best 目录
        if os.path.basename(args.mona_path) != "mona_best":
            # 如果用户只提供了 checkpoints 目录，自动添加 mona_best
            potential_best_path = os.path.join(args.mona_path, "mona_best")
            if os.path.exists(potential_best_path):
                args.mona_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.mona_path}")
        
        # 查找权重文件
        if os.path.exists(args.mona_path):
            checkpoint_files = [f for f in os.listdir(args.mona_path) 
                              if f.startswith('mona_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个 Mona 权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.mona_path} 目录存在但没有找到 mona_epoch_*.pt 文件")
                print(f"   请确保您的 Mona 权重文件命名格式为: mona_epoch_X.pt")
        else:
            print(f"❌ Mona 路径不存在: {args.mona_path}")
            print(f"   如果您没有训练 Mona，可以去掉 --enable_mona 参数")
    
    # 🔍 检查 TAM 权重文件
    if args.enable_tam:
        print(f"\n🔍 检查 TAM 权重...")
        
        # 检查是否是具体的 best 目录
        if os.path.basename(args.tam_path) != "tam_best":
            # 如果用户只提供了 checkpoints 目录，自动添加 tam_best
            potential_best_path = os.path.join(args.tam_path, "tam_best")
            if os.path.exists(potential_best_path):
                args.tam_path = potential_best_path
                print(f"✅ 自动调整为最佳权重目录: {args.tam_path}")
        
        # 查找权重文件
        if os.path.exists(args.tam_path):
            checkpoint_files = [f for f in os.listdir(args.tam_path) 
                              if f.startswith('tam_epoch_') and f.endswith('.pt')]
            if checkpoint_files:
                print(f"✅ 找到 {len(checkpoint_files)} 个 TAM 权重文件:")
                for f in checkpoint_files:
                    print(f"   - {f}")
            else:
                print(f"⚠️ 警告: {args.tam_path} 目录存在但没有找到 tam_epoch_*.pt 文件")
                print(f"   请确保您的 TAM 权重文件命名格式为: tam_epoch_X.pt")
        else:
            print(f"❌ TAM 路径不存在: {args.tam_path}")
            print(f"   如果您没有训练 TAM，可以去掉 --enable_tam 参数")
    
    print(f"🔍 自动检测的路径:")
    print(f"  📁 项目根目录: {project_root}")
    print(f"  🎯 模型路径: {args.model_path}")
    print(f"  📂 评估数据路径: {args.eval_data_path}")
    print(f"  🔧 Face Enhancer路径: {args.face_enhancer_path}")
    print(f"  🔧 DiffAttention路径: {args.diffattention_path}")
    print(f"  🔧 MoH路径: {args.moh_path}")
    print(f"  🔧 TAM路径: {args.tam_path}")
    
    if not os.path.exists(args.model_path):
        print("Base Model not found, downloading from Hugging Face...")
        snapshot_download(
            repo_id="BestWishYsh/ConsisID-preview", local_dir=args.model_path
        )
    else:
        print(f"Base Model already exists in {args.model_path}, skipping download.")

    main(args)
