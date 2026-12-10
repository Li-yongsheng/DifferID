import os

import cv2
from huggingface_hub import snapshot_download
from transformers import CLIPModel, CLIPProcessor
import pandas as pd
import argparse
import sys
import numpy as np


def compute_clip_score(video_path, model, processor, prompt, device, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []

    for i in range(num_frames):
        frame_idx = int(i * total_frames / num_frames)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            print(f"Warning: Frame at index {frame_idx} could not be read.")

    cap.release()

    if model is not None:
        inputs = processor(text=prompt, images=frames, return_tensors="pt", padding=True, truncation=True)
        inputs.to(device)
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image
        average_score = logits_per_image.mean().item()

    return average_score


def get_clipscore(
    device = "cuda",
    model_path = "../ckpts/data_process/clip-vit-base-patch32",
    prompt = "your prompt",
    video_file_path = "path/your.mp4",
    results_file_path = "clipscore.txt",
):

    if not os.path.exists(model_path):
        print("Model not found, downloading from Hugging Face...")
        snapshot_download(repo_id="openai/clip-vit-base-patch32", local_dir=model_path)
    else:
        print(f"Model already exists in {model_path}, skipping download.")

    clip_model = CLIPModel.from_pretrained(model_path)
    clip_processor = CLIPProcessor.from_pretrained(model_path)
    clip_model.to(device)

    clip_score = compute_clip_score(video_file_path, clip_model, clip_processor, prompt, device, num_frames=16)

    # Write results to file
    with open(results_file_path, 'w') as f:
        f.write(f"clip score: {clip_score}\n")

    # Print results
    print(f"clip score: {clip_score}")
    return clip_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch calculate CLIP scores for videos.")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing the generated videos.")
    parser.add_argument("--meta_data_path", type=str, required=True, help="Path to the evaluation CSV file.")
    parser.add_argument("--gender", type=str, default="woman", choices=["man", "woman"], help="Gendered prompt to use ('man' or 'woman').")
    parser.add_argument("--model_path", type=str, default="../ckpts/data_process/clip-vit-base-patch32", help="Path to the CLIP model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the model on.")
    args = parser.parse_args()

    # --- 1. Load CLIP model once ---
    print("Loading CLIP model...")
    model_path = args.model_path
    device = args.device
    if not os.path.exists(model_path):
        print("Model not found, downloading from Hugging Face...")
        snapshot_download(repo_id="openai/clip-vit-base-patch32", local_dir=model_path)
    
    clip_model = CLIPModel.from_pretrained(model_path)
    clip_processor = CLIPProcessor.from_pretrained(model_path)
    clip_model.to(device)
    print("CLIP model loaded.")

    # --- 2. Load metadata and create prompt map ---
    print(f"\n=== 📋 DEBUGGING: CSV Metadata Processing ===")
    print(f"Loading CSV from: {args.meta_data_path}")
    print(f"Selected gender: {args.gender}")
    
    try:
        df = pd.read_csv(args.meta_data_path)
        print(f"CSV loaded successfully. Shape: {df.shape}")
        print(f"CSV columns: {list(df.columns)}")
        print(f"CSV content:\n{df}")
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {args.meta_data_path}")
        sys.exit(1)

    prompt_column = f"Refined_{args.gender}"
    print(f"\nUsing column: '{prompt_column}'")
    
    if prompt_column not in df.columns:
        print(f"Error: Column '{prompt_column}' not found in the metadata file.")
        sys.exit(1)

    print(f"\n=== 🔄 DEBUGGING: {{class_token}} Replacement ===")
    print("Before replacement:")
    for idx, row in df.iterrows():
        original_prompt = row[prompt_column]
        print(f"  Index {row['index']}: '{original_prompt[:80]}...'")
        print(f"    Class value: '{row['Class']}'")

    # Replace {class_token} with the selected gender
    print(f"Replacing {{class_token}} with: '{args.gender}'")
    df[prompt_column] = df.apply(lambda row: row[prompt_column].replace('{class_token}', args.gender), axis=1)
    
    print("\nAfter replacement:")
    for idx, row in df.iterrows():
        replaced_prompt = row[prompt_column]
        print(f"  Index {row['index']}: '{replaced_prompt[:80]}...'")
    
    prompt_map = df.set_index('index')[prompt_column].to_dict()
    print(f"\nFinal prompt_map keys: {list(prompt_map.keys())}")
    print("=" * 60)

    # --- 3. Loop through videos and evaluate ---
    video_files = [f for f in os.listdir(args.video_dir) if f.endswith(('.mp4', '.avi', '.mov', '.gif'))]
    all_clip_scores = []

    print(f"\n=== 🎬 DEBUGGING: Video Processing ===")
    print(f"Found {len(video_files)} video files: {video_files}")
    print(f"Available prompt indices: {list(prompt_map.keys())}")
    print("=" * 60)

    for video_name in video_files:
        video_index_str = os.path.splitext(video_name)[0]
        
        print(f"\n📹 Video: '{video_name}' -> Index string: '{video_index_str}'")
        
        if not video_index_str.isdigit():
            print(f"   ❌ INDEX CHECK FAILED: '{video_index_str}' is not purely numeric")
            print(f"   Warning: Skipping {video_name}, filename does not start with a numeric index.")
            continue
        
        video_index = int(video_index_str)
        print(f"   ✅ INDEX EXTRACTED: {video_index}")

        if video_index not in prompt_map:
            print(f"   ❌ PROMPT LOOKUP FAILED: Index {video_index} not found in {list(prompt_map.keys())}")
            print(f"   Warning: Skipping {video_name}, no corresponding prompt found for index {video_index}.")
            continue

        video_path = os.path.join(args.video_dir, video_name)
        prompt = prompt_map[video_index]
        
        print(f"   ✅ MATCH SUCCESS: Found prompt for index {video_index}")
        print(f"   📂 Video path: {video_path}")
        print(f"   📝 Final prompt (first 100 chars): '{prompt[:100]}...'")
        print(f"   📄 COMPLETE PROMPT:")
        print(f"      {prompt}")
        print(f"\nProcessing video: {video_path}")

        try:
            clip_score = compute_clip_score(video_path, clip_model, clip_processor, prompt, device, num_frames=16)
            
            print(f"  -> clip score: {clip_score:.4f}")
            all_clip_scores.append(clip_score)

        except Exception as e:
            print(f"An error occurred while processing {video_name}: {e}")

    # --- 4. Calculate and print average score ---
    if all_clip_scores:
        avg_clip = np.mean(all_clip_scores)
        print("\n--------------------")
        print(f"Batch Evaluation Summary ({len(all_clip_scores)} videos):")
        print(f"  Average CLIP Score: {avg_clip:.4f}")
        print("--------------------")
    else:
        print("No videos were evaluated.")