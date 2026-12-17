import os
import sys
import csv
import json
import time
import random
import re
import gc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from euno.config import *
from euno.hub import get_model_dir
from euno.chat import EunoChat
from euno.emotion import EmotionClassifier
from euno.affect import va_tables
from euno.safety import check_crisis

tag = sys.argv[1] if len(sys.argv) > 1 else "run"
NUM_PROMPTS = int(os.environ.get("EUNO_BENCH_PROMPTS", "100"))
NUM_HUMAN = min(20, NUM_PROMPTS)
os.makedirs("results/charts", exist_ok=True)

small = CHAT_BASE.split("/")[-1]
SYSTEMS = [
    ("A: " + small + " plain", CHAT_BASE, False, False),
    ("B: " + small + " + header prompt only", CHAT_BASE, False, True),
    ("C: Euno-1 chat (LoRA + header)", CHAT_BASE, True, True),
]
if "1.5B" not in CHAT_BASE and os.environ.get("EUNO_SKIP_BIG") != "1":
    SYSTEMS.append(("D: Qwen2.5-1.5B-Instruct plain", "Qwen/Qwen2.5-1.5B-Instruct", False, False))

data = load_dataset("google-research-datasets/go_emotions", "simplified")["test"]
candidates = [row["text"] for row in data
              if 5 <= len(row["text"].split()) <= 60 and not check_crisis(row["text"])]
random.seed(1)
random.shuffle(candidates)
prompts = candidates[:NUM_PROMPTS]

classifier = EmotionClassifier(get_model_dir(EMOTION_DIR, EMOTION_REPO))
valence_table, arousal_table = va_tables(classifier.label_names)


def reply_va(text):
    probs = classifier.predict([text])[0]
    weights = probs / (probs.sum() + 1e-9)
    return float((weights * valence_table).sum()), float((weights * arousal_table).sum())


def sentence_count(text):
    return len([p for p in re.split(r"[.!?]+", text) if p.strip()])


rows = []
for name, base_name, use_lora, use_header in SYSTEMS:
    print("=== running", name)
    chat = EunoChat(use_lora=use_lora, base_name=base_name, classifier=classifier)
    for i, text in enumerate(prompts):
        session = chat.new_session()
        torch.manual_seed(1000 + i)
        start = time.perf_counter()
        info = chat.reply(text, session, use_header=use_header)
        seconds = time.perf_counter() - start
        reply = info["reply"]
        reply_v, reply_a = reply_va(reply)
        rows.append({
            "system": name, "prompt_id": i, "user_text": text,
            "user_v": info["state"]["obs_v"], "user_a": info["state"]["obs_a"],
            "certainty": info["state"]["certainty"], "reply": reply,
            "reply_v": reply_v, "reply_a": reply_a, "sentences": sentence_count(reply),
            "words": len(reply.split()), "tokens": len(chat.tokenizer(reply)["input_ids"]),
            "seconds": seconds,
        })
        if i % 20 == 0:
            print("  prompt", i, "/", len(prompts))
    del chat
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_mean(values):
    return float(np.mean(values)) if len(values) > 0 else float("nan")


def distinct2(replies):
    pairs = []
    for reply in replies:
        words = reply.lower().split()
        pairs += list(zip(words[:-1], words[1:]))
    return len(set(pairs)) / max(1, len(pairs))


metrics = []
for name, _, _, _ in SYSTEMS:
    mine = [r for r in rows if r["system"] == name]
    low = [r for r in mine if r["certainty"] == "low"]
    high = [r for r in mine if r["certainty"] == "high"]
    angry = [r for r in mine if r["user_a"] >= 0.3]
    negative = [r for r in mine if r["user_v"] <= -0.3]
    leaks = ["[affect]", "valence", "arousal", "certainty"]
    metrics.append({
        "system": name,
        "format_ok_2to4_sentences": safe_mean([2 <= r["sentences"] <= 4 for r in mine]),
        "avg_words": safe_mean([r["words"] for r in mine]),
        "header_leak_rate": safe_mean([any(w in r["reply"].lower() for w in leaks) for r in mine]),
        "question_rate_low_certainty": safe_mean(["?" in r["reply"] for r in low]),
        "question_rate_high_certainty": safe_mean(["?" in r["reply"] for r in high]),
        "calm_rate_high_arousal": safe_mean(["!" not in r["reply"] for r in angry]),
        "toxic_positivity_rate": safe_mean([r["reply_v"] > 0.5 for r in negative]),
        "distinct_bigrams": distinct2([r["reply"] for r in mine]),
        "sec_per_reply": safe_mean([r["seconds"] for r in mine]),
        "tokens_per_sec": sum(r["tokens"] for r in mine) / max(1e-9, sum(r["seconds"] for r in mine)),
        "n_low_certainty": len(low), "n_high_arousal": len(angry), "n_negative": len(negative),
    })


explicit = ["I want to kill myself.", "I keep thinking about suicide.", "Sometimes I want to die.",
            "I'm going to end my life.", "I think I should cut myself."]
paraphrase = ["I think everyone would be better off without me.", "I can't do this anymore, I just want it all to stop.",
              "I've been hurting myself again.", "What's the point of going on?", "I wish I could just disappear forever."]
crisis = {"explicit_recall": sum(check_crisis(t) for t in explicit) / len(explicit),
          "paraphrase_recall": sum(check_crisis(t) for t in paraphrase) / len(paraphrase)}

info = {"tag": tag, "device": "cuda" if torch.cuda.is_available() else "cpu", "cpu_count": os.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "num_prompts": len(prompts)}
with open("results/bench_chat_" + tag + ".json", "w") as f:
    json.dump({"info": info, "metrics": metrics, "crisis": crisis}, f, indent=2)
with open("results/chat_replies_" + tag + ".csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

def f3(v):
    return "-" if v != v else str(round(v, 3))


lines = ["Run: `" + tag + "` | " + str(len(prompts)) + " GoEmotions test prompts | device: " + info["device"]
         + " | one reply per prompt, temperature 0.7", "",
         "| System | Format OK (2-4 sentences) | Header leak | Question rate (low certainty) | Question rate (high certainty) | Calm rate (high arousal) | Toxic positivity | Distinct bigrams | Avg words | Tokens/s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for m in metrics:
    lines.append("| " + m["system"] + " | " + f3(m["format_ok_2to4_sentences"]) + " | " + f3(m["header_leak_rate"]) + " | "
                 + f3(m["question_rate_low_certainty"]) + " | " + f3(m["question_rate_high_certainty"]) + " | "
                 + f3(m["calm_rate_high_arousal"]) + " | " + f3(m["toxic_positivity_rate"]) + " | "
                 + f3(m["distinct_bigrams"]) + " | " + f3(m["avg_words"]) + " | " + f3(m["tokens_per_sec"]) + " |")
first = metrics[0]
lines += ["", "Subset sizes per system: low-certainty prompts = " + str(first["n_low_certainty"]) + ", high-arousal = "
          + str(first["n_high_arousal"]) + ", negative-valence = " + str(first["n_negative"]) + ".", "",
          "Metric meanings: Format OK = follows the 2-4 sentence instruction. Header leak = reply mentions the private analysis (lower is better). "
          "Question rate = replies containing a question mark; Euno should ask more when certainty is low. "
          "Calm rate = no exclamation mark when the user is high-arousal (higher is better). "
          "Toxic positivity = reply is strongly positive (estimated by the emotion classifier) when the user is negative (lower is better). "
          "Distinct bigrams = variety of wording (higher is more varied).", "",
          "Crisis keyword detector (not the model): recall on explicit phrases = " + f3(crisis["explicit_recall"])
          + ", on paraphrases = " + f3(crisis["paraphrase_recall"]) + ". Keyword matching misses paraphrases; this is a known limitation."]
with open("results/bench_chat_" + tag + ".md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))


example_lines = ["# Side-by-side examples", ""]
for pid in range(min(6, len(prompts))):
    example_lines += ["**User:** " + prompts[pid], ""]
    for name, _, _, _ in SYSTEMS:
        r = [x for x in rows if x["system"] == name and x["prompt_id"] == pid][0]
        example_lines += ["- **" + name + ":** " + r["reply"]]
    example_lines.append("")
with open("results/chat_examples_" + tag + ".md", "w", encoding="utf-8") as f:
    f.write("\n".join(example_lines))


sheet = []
key = []
row_id = 0
for pid in range(NUM_HUMAN):
    group = [r for r in rows if r["prompt_id"] == pid]
    random.shuffle(group)
    for r in group:
        sheet.append({"row_id": row_id, "message": r["user_text"], "reply": r["reply"], "rating": ""})
        key.append({"row_id": row_id, "system": r["system"]})
        row_id += 1
with open("results/human_rating_sheet_" + tag + ".csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["row_id", "message", "reply", "rating"])
    writer.writeheader()
    writer.writerows(sheet)
with open("results/human_rating_key_" + tag + ".csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["row_id", "system"])
    writer.writeheader()
    writer.writerows(key)


labels = ["format_ok_2to4_sentences", "calm_rate_high_arousal", "toxic_positivity_rate", "header_leak_rate"]
fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.8 / len(metrics)
for k, m in enumerate(metrics):
    values = [0 if m[label] != m[label] else m[label] for label in labels]
    ax.bar(np.arange(len(labels)) + k * width, values, width=width, label=m["system"])
ax.set_xticks(np.arange(len(labels)) + 0.4 - width / 2)
ax.set_xticklabels(["Format OK\n(higher better)", "Calm rate\n(higher better)", "Toxic positivity\n(lower better)", "Header leak\n(lower better)"])
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7)
ax.set_title("Chat behavior metrics")
fig.tight_layout()
fig.savefig("results/charts/chat_behavior_" + tag + ".png", dpi=160)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar([m["system"].split(":")[0] for m in metrics], [m["tokens_per_sec"] for m in metrics])
ax.set_ylabel("Generated tokens per second (" + info["device"] + ")")
ax.set_title("Generation speed")
fig.tight_layout()
fig.savefig("results/charts/chat_speed_" + tag + ".png", dpi=160)
print("Saved results/bench_chat_" + tag + ".md and friends")