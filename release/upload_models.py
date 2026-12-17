import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from huggingface_hub import login, HfApi
from euno.config import *

login() 
api = HfApi()
uploads = [
    ("models/euno-1-emotion", EMOTION_REPO, "release/MODEL_CARD_emotion.md"),
    ("models/euno-1-chat-lora", CHAT_REPO, "release/MODEL_CARD_chat.md"),
]
for folder, repo_id, card in uploads:
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=repo_id, repo_type="model")
    print("uploaded", repo_id)