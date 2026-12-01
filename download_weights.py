from huggingface_hub import login, hf_hub_download
import os
from dotenv import load_dotenv
load_dotenv()


login(token=os.getenv("HF_TOKEN"))

# repo id -> local folder
CHECKPOINTS = {
    "timm/vit_large_patch14_dinov2.lvd142m": "checkpoints/dinov2_vitl14",   # DINOv2 ViT-L/14, no registers
    "MahmoodLab/UNI2-h": "checkpoints/uni2",    # UNI2-h (ViT-H/14, 8 register tokens)
}

for repo_id, local_dir in CHECKPOINTS.items():
    local_dir = os.path.abspath(local_dir)
    path = os.path.join(local_dir, "pytorch_model.bin")
    print(f"{repo_id}: checking {path}")
    if os.path.isfile(path):
        print(f"{repo_id}: already exists, skipping")
        continue
    os.makedirs(local_dir, exist_ok=True)
    print(f"{repo_id}: downloading to {local_dir}")
    hf_hub_download(repo_id, filename="pytorch_model.bin", local_dir=local_dir)
    print(f"{repo_id}: downloaded to {path}")
print('Done')
