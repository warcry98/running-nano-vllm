from huggingface_hub import snapshot_download
import os

# Directory to store downloaded models locally
local_dir = "./models"
os.makedirs(local_dir, exist_ok=True)

models = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "intfloat/e5-small-v2",
]

for mid in models:
    if mid:
        print(f"Downloading {mid} ...")
        snapshot_download(
            repo_id=mid,
            local_dir=os.path.join(local_dir, mid.replace("/", "_")),  # store each model separately
        )
        print(f"✅ Finished downloading {mid}")