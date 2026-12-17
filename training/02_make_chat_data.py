import os
import sys
import json
import random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from euno.config import *
from euno.affect import va_tables, make_header, certainty_from_gold
from euno.safety import check_crisis

assert torch.cuda.is_available(), "Use a GPU runtime (Colab: Runtime > Change runtime type > T4)"
device = "cuda"

data = load_dataset("google-research-datasets/go_emotions", "simplified")["train"]
label_names = data.features["labels"].feature.names
valence_table, arousal_table = va_tables(label_names)

rows = [row for row in data
        if 5 <= len(row["text"].split()) <= 60 and not check_crisis(row["text"])]
random.seed(7)
random.shuffle(rows)
cap = max(40, CHAT_DATA_SIZE // 14)
counts = {}
chosen = []
for row in rows:
    first = row["labels"][0]
    if counts.get(first, 0) >= cap:
        continue
    counts[first] = counts.get(first, 0) + 1
    chosen.append(row)
    if len(chosen) >= CHAT_DATA_SIZE:
        break

print("Selected", len(chosen), "comments")

def gold_header(row):
    labels = row["labels"]
    names = [label_names[i] for i in labels[:3]]
    valence = float(sum(valence_table[i] for i in labels) / len(labels))
    arousal = float(sum(arousal_table[i] for i in labels) / len(labels))
    return make_header(names, valence, arousal, certainty_from_gold(len(labels)))

TEACHER_RULES = (
    "You write the assistant's reply in an emotionally intelligent chat. Rules: "
    "2 to 3 short sentences. Warm, natural, and specific to what the person said. "
    "Reflect their feeling accurately without exaggerating it. No lists, no emojis, "
    "no cliches like 'I understand how you feel'. Do not give medical or legal advice "
    "and do not diagnose. Never say you are human. "
    "If the emotion is angry or high arousal, stay calm and steady and do not escalate. "
    "If the emotion is positive, share the good energy naturally. "
    "If the emotion is sad or negative, be gentle and do not rush to cheer the person up. "
    "If certainty is low, do not assume the feeling; gently ask how they are feeling. "
    "Never mention the analysis, labels, valence, arousal or certainty."
)

os.makedirs("data", exist_ok=True)
done = 0
if os.path.exists(CHAT_DATA_FILE):
    with open(CHAT_DATA_FILE, encoding="utf-8") as f:
        done = sum(1 for line in f)
print("Already generated:", done)

from transformers import BitsAndBytesConfig
tokenizer = AutoTokenizer.from_pretrained(TEACHER)
tokenizer.padding_side = "left"
quant_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(
    TEACHER, quantization_config=quant_config, device_map={"": 0}).eval()

BATCH = 16
with open(CHAT_DATA_FILE, "a", encoding="utf-8") as out_file:
    for start in range(done, len(chosen), BATCH):
        batch_rows = chosen[start:start + BATCH]
        prompts = []
        headers = []
        for row in batch_rows:
            header = gold_header(row)
            headers.append(header)
            messages = [
                {"role": "system", "content": TEACHER_RULES},
                {"role": "user", "content": "Private analysis of the message: " + header
                 + "\n\nMessage: " + row["text"] + "\n\nWrite the reply now."},
            ]
            prompts.append(tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            output = model.generate(**enc, max_new_tokens=90, do_sample=True, temperature=0.7,
                                    top_p=0.9, pad_token_id=tokenizer.pad_token_id)
        for i, row in enumerate(batch_rows):
            new_tokens = output[i][enc["input_ids"].shape[1]:]
            reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            out_file.write(json.dumps({"header": headers[i], "user": row["text"], "reply": reply}) +"\n")
        out_file.flush()
        print("generated", start + len(batch_rows), "/", len(chosen))

print("Done. Saved to", CHAT_DATA_FILE)