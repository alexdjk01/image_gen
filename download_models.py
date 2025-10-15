import os
from huggingface_hub import snapshot_download

TARGET_DIR = "models/flux_schnell"
print(os.path.abspath(TARGET_DIR))
if not os.path.exists(TARGET_DIR):
    print("Downloading model weights...")
    snapshot_download(
        repo_id="black-forest-labs/FLUX.1-schnell",
        local_dir=TARGET_DIR,
        local_dir_use_symlinks=False,
    )
else:
    print("Models already present.")