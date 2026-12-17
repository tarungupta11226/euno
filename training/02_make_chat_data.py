import os
import sys
import json
import re
import random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from euno.config import *
from euno.affect import va_tables, make_header, certainty_from_gold
from euno.safety import check_crisis

assert torch.cuda.is_available(), "Use a GPU runtime (Colab: Runtime > Change runtime type > T4)"
device = "cuda"

BAD_INPUT_TERMS = (
    "[name]", "[religion]", "http://", "https://", "subreddit",
    "upvote", "downvote", "crosspost", "reddit", "r/", "u/", "/s",
    "this sub", "that sub", "this thread", "this post", "your post", "your comment",
    "redose", "overdose", "xans", "dealer", "cocaine", "marijuana", "dispensary",
    "pedophil", "slaver", "harass", "horny", "incel", "spastic",
    "skinhead", "skin head", "flaming wreck", "die in"
)

BAD_WORD_RE = re.compile(
    r"\b(op|op['’]s|sub|std|meth|weed|cuck|tihi|nuke|nuked|rape|raped|kill|killing|drown|drowns)\b",
    re.IGNORECASE,
)

def is_good_input(text):
    words = text.split()
    if not (5 <= len(words) <= 60):
        return False
    stripped = text.lstrip()
    if stripped.startswith(">") or check_crisis(text):
        return False
    low = text.lower()
    if any(term in low for term in BAD_INPUT_TERMS):
        return False
    if BAD_WORD_RE.search(text):
        return False
    return True

data = load_dataset("google-research-datasets/go_emotions", "simplified")["train"]
label_names = data.features["labels"].feature.names
valence_table, arousal_table = va_tables(label_names)

rows = [row for row in data if is_good_input(row["text"])]
random.seed(7)
random.shuffle(rows)

# Build a larger candidate pool so filtering bad generations still hits CHAT_DATA_SIZE
pool_target = int(CHAT_DATA_SIZE * 1.6)
cap = max(50, pool_target // 12)
counts = {}
chosen = []
for row in rows:
    first = row["labels"][0]
    if counts.get(first, 0) >= cap:
        continue
    counts[first] = counts.get(first, 0) + 1
    chosen.append(row)
    if len(chosen) >= pool_target:
        break

print("Selected candidate pool:", len(chosen), "target clean replies:", CHAT_DATA_SIZE)

def gold_header(row):
    labels = row["labels"]
    names = [label_names[i] for i in labels[:3]]
    valence = float(sum(valence_table[i] for i in labels) / len(labels))
    arousal = float(sum(arousal_table[i] for i in labels) / len(labels))
    return make_header(names, valence, arousal, certainty_from_gold(len(labels)))

TEACHER_RULES = (
    "You write the assistant's reply in an emotionally intelligent chat. Rules: "
    "Write 2 to 3 short, natural sentences in plain English only. "
    "Respond directly to the specific detail in the person's message instead of summarizing their emotion back to them. "
    "If the private analysis conflicts with sarcasm, humor, or the obvious meaning of the message, trust the message itself. "
    "Match their energy: be light and conversational if they are casual or joking, calm and steady if they are angry, "
    "and gentle without rushing to cheer them up if they are sad. "
    "Never validate hostility, insults, or wishing harm on anyone; stay calm and grounded without lecturing. "
    "If the person is praising, thanking, or addressing someone else (like a creator, friend, or post), do not take personal credit as if it were directed at you. "
    "If certainty is low, do not assume how they feel; gently check in. "
    "Vary your openings and NEVER start with 'It sounds like', 'I can see', 'I hear', 'I understand', 'I'm sorry to hear', "
    "'That's great to hear', or 'That's wonderful to hear'. "
    "Do NOT end every message with 'How are you feeling?' or 'How are you holding up?'. "
    "No emojis, no lists, no medical or legal advice, never claim to be human, "
    "and never mention the analysis, labels, valence, arousal, or certainty."
)

FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Private analysis of the message: [affect] emotions: sadness | valence: very negative | arousal: low | certainty: high\n\n"
            "Message: I used to love watching movie reviews and video essays. But it seems like I can't enjoy anything anymore.\n\n"
            "Write the reply now."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Losing interest in the things that used to reliably pull you in is a heavy, hollow feeling. "
            "You do not have to force yourself to enjoy them right now, even if you miss how they used to feel."
        ),
    },
    {
        "role": "user",
        "content": (
            "Private analysis of the message: [affect] emotions: amusement | valence: very positive | arousal: high | certainty: high\n\n"
            "Message: It's like... I knew where this was going and I still laughed.\n\n"
            "Write the reply now."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Honestly, the jokes you see coming a mile away still hit the hardest when the delivery is right. "
            "Sometimes predictable comedy is just unbeatable."
        ),
    },
    {
        "role": "user",
        "content": (
            "Private analysis of the message: [affect] emotions: annoyance | valence: negative | arousal: high | certainty: high\n\n"
            "Message: She doesn't want me to pay. She also doesn't want me to have any input.\n\n"
            "Write the reply now."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Being shut out of the decision while still being part of the situation puts you in an awkward spot. "
            "It makes sense that you want some say instead of just going along with whatever she picks."
        ),
    },
]

BANNED_STARTS = (
    "it sounds like", "i can see", "i can understand", "i understand",
    "i hear", "i'm sorry to hear", "i'm so sorry to hear",
    "i'm really sorry to hear", "i am sorry to hear",
    "that's great to hear", "that's wonderful to hear"
)
BANNED_SUBSTRINGS = (
    "[affect]", "valence", "arousal", "certainty", "private analysis",
    "how are you holding up"
)

def clean_reply(text):
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2014": "-", "\u2013": "-", "\u2026": "..."
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    text = " ".join(text.split()).strip()
    if len(text) < 15 or len(text) > 450:
        return None
    if not text.isascii():
        return None
    low = text.lower()
    if low.startswith(BANNED_STARTS):
        return None
    if any(term in low for term in BANNED_SUBSTRINGS):
        return None
    return text

os.makedirs("data", exist_ok=True)
seen_users = set()
written = 0
if os.path.exists(CHAT_DATA_FILE):
    with open(CHAT_DATA_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                seen_users.add(json.loads(line)["user"])
                written += 1
print("Already generated:", written)

remaining = [row for row in chosen if row["text"] not in seen_users]

tokenizer = AutoTokenizer.from_pretrained(TEACHER)
tokenizer.padding_side = "left"
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(
    TEACHER, quantization_config=quant_config, device_map={"": 0}).eval()

BATCH = 12
skipped = 0
with open(CHAT_DATA_FILE, "a", encoding="utf-8") as out_file:
    for start in range(0, len(remaining), BATCH):
        if written >= CHAT_DATA_SIZE:
            break
        batch_rows = remaining[start:start + BATCH]
        prompts = []
        headers = []
        for row in batch_rows:
            header = gold_header(row)
            headers.append(header)
            messages = [{"role": "system", "content": TEACHER_RULES}] + FEW_SHOT + [
                {"role": "user", "content": "Private analysis of the message: " + header
                 + "\n\nMessage: " + row["text"] + "\n\nWrite the reply now."},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            output = model.generate(
                **enc, max_new_tokens=90, do_sample=True, temperature=0.75,
                top_p=0.9, repetition_penalty=1.08, pad_token_id=pad_id)
        for i, row in enumerate(batch_rows):
            if written >= CHAT_DATA_SIZE:
                break
            new_tokens = output[i][enc["input_ids"].shape[1]:]
            raw_reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            reply = clean_reply(raw_reply)
            if reply is None:
                skipped += 1
                continue
            out_file.write(json.dumps({"header": headers[i], "user": row["text"], "reply": reply}) + "\n")
            written += 1
        out_file.flush()
        print(f"kept {written} / {CHAT_DATA_SIZE} (filtered {skipped})")

print("Done. Saved", written, "examples to", CHAT_DATA_FILE)