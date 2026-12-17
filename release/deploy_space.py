import os
import sys
import shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from huggingface_hub import login, HfApi
from euno.config import *

BUILD = "space_build"
if os.path.exists(BUILD):
    shutil.rmtree(BUILD)
os.makedirs(BUILD + "/euno")
for name in os.listdir("euno"):
    if name.endswith(".py"):
        shutil.copy("euno/" + name, BUILD + "/euno/" + name)
shutil.copy("app/app.py", BUILD + "/app.py")

with open(BUILD + "/requirements.txt", "w") as f:
    f.write("torch==2.8.0\ntransformers\npeft\nnumpy\nmatplotlib\nhuggingface_hub\n")

readme = (
    "---\n"
    "title: Euno-1 Demo\n"
    "emoji: 🟣\n"
    "colorFrom: indigo\n"
    "colorTo: purple\n"
    "sdk: gradio\n"
    "sdk_version: 5.50.0\n"
    "python_version: 3.12.12\n"
    "app_file: app.py\n"
    "pinned: false\n"
    "license: apache-2.0\n"
    "short_description: Emotion-aware chat demo (research beta)\n"
    "models:\n"
    "- " + EMOTION_REPO + "\n"
    "- " + CHAT_REPO + "\n"
    "- " + CHAT_BASE + "\n"
    "preload_from_hub:\n"
    "- " + CHAT_BASE + "\n"
    "- " + CHAT_REPO + "\n"
    "- " + EMOTION_REPO + "\n"
    "---\n\n"
    "# Euno-1 demo\n\nEmotion-aware chat (research beta, not a mental-health tool). "
    "Code: https://github.com/tarungupta11226/euno\n"
)
with open(BUILD + "/README.md", "w", encoding="utf-8") as f:
    f.write(readme)

login()
api = HfApi()
api.upload_folder(folder_path=BUILD, repo_id=SPACE_REPO, repo_type="space")
print("Uploaded. Open https://huggingface.co/spaces/" + SPACE_REPO)