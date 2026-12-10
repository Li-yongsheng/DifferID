import os
from huggingface_hub import snapshot_download


if __name__ == "__main__":
    model_path = "../../ckpts"
    clip_model_path = os.path.join(model_path, "data_process", "clip-vit-base-patch32")
    # Check for a key component from the main weights repo, like the face_encoder directory
    consisid_component_path = os.path.join(model_path, "face_encoder") 

    print("--- Running script to download evaluation models ---")

    # 1. Download CLIP model
    print(f"\n[1/2] Checking for CLIP model...")
    if not os.path.exists(clip_model_path):
        print(f"CLIP model not found at '{clip_model_path}'.")
        print("Downloading from openai/clip-vit-base-patch32... (This might take a while)")
        try:
            snapshot_download(repo_id="openai/clip-vit-base-patch32", local_dir=clip_model_path)
            print("CLIP model downloaded successfully.")
        except Exception as e:
            print(f"ERROR: Failed to download CLIP model. Reason: {e}")
    else:
        print(f"CLIP model already exists at '{clip_model_path}'. Skipping.")

    # 2. Download ConsisID preview weights
    print(f"\n[2/2] Checking for ConsisID preview weights...")
    if not os.path.exists(consisid_component_path):
        print(f"A key component of ConsisID weights not found (checking for '{consisid_component_path}').")
        print("Downloading from BestWishYsh/ConsisID-preview... (This might be large and take a while)")
        try:
            snapshot_download(repo_id="BestWishYsh/ConsisID-preview", local_dir=model_path)
            print("ConsisID preview weights downloaded successfully.")
        except Exception as e:
            print(f"ERROR: Failed to download ConsisID preview weights. Reason: {e}")
    else:
        print(f"ConsisID preview weights appear to already exist in '{model_path}'. Skipping.")
    
    print("\n--- Script finished ---")
