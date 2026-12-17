import os
from huggingface_hub import snapshot_download

def get_model_dir(local_dir, repo_id):
    """Use the local folder if it exists, otherwise download from Hugging Face."""
    if os.path.isdir(local_dir) and len(os.listdir(local_dir)) > 0:
        return local_dir
    print("Downloading", repo_id, "from Hugging Face...")
    return snapshot_download(repo_id=repo_id)