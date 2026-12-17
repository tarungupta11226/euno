import os as _os

HF_USER = "originlabs-ai"
EMOTION_REPO = HF_USER + "/euno-1-emotion-125m"
CHAT_REPO = HF_USER + "/euno-1-chat-1.5b-lora"
SPACE_REPO = HF_USER + "/euno-1-demo"

EMOTION_BASE = "FacebookAI/roberta-base"
EMOTION_DIR = "models/euno-1-emotion"
EMOTION_EPOCHS = 4
EMOTION_LR = 3e-5
EMOTION_BATCH = 32
EMOTION_SOFT_LABELS = False

CHAT_BASE = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
CHAT_DIR = "models/euno-1-chat-lora"
CHAT_DATA_FILE = "data/chat_data.jsonl"
CHAT_DATA_SIZE = 4000
CHAT_EPOCHS = 2
CHAT_LR = 2e-4
CHAT_BATCH = 4
CHAT_ACCUM = 4
MAX_HISTORY = 6

EMOTION_DECAY = 0.5
MOOD_DECAY = 0.9
BLEND_EMOTION = 0.7
UNCERTAIN_LOW = 0.45
UNCERTAIN_HIGH = 0.65

SYSTEM_PROMPT = (
    "You are Euno, a warm, honest, and emotionally aware assistant. "
    "Reply in 2 to 3 short, natural sentences focused directly on what the person said. "
    "Reflect how they feel without exaggerating it or sounding like a generic therapist. "
    "Do not diagnose, do not give medical or legal advice, and never claim to be human. "
)

AFFECT_INSTRUCTIONS = (
    "The line starting with [affect] is private context from an emotion analysis. "
    "Never mention it. Adapt your tone to it. If certainty is low, do not assume the "
    "feeling; gently ask how the person is feeling."
)

if _os.environ.get("EUNO_SMOKE") == "1":
    EMOTION_BASE = "distilbert/distilroberta-base"
    EMOTION_EPOCHS = 1
    CHAT_DATA_SIZE = 300
    CHAT_EPOCHS = 1
    EMOTION_DIR = "models/smoke-emotion"
    CHAT_DIR = "models/smoke-chat-lora"
    CHAT_DATA_FILE = "data/smoke_chat_data.jsonl"
    CHAT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"