import os
import sys
import json
import time
import platform
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from euno.config import *
from euno.hub import get_model_dir
from euno.affect import to_ekman
from euno.metrics import sigmoid, make_multi_hot, predict_labels, expected_calibration_error

tag = sys.argv[1] if len(sys.argv) > 1 else "run"
latency_only = len(sys.argv) > 2 and sys.argv[2] == "latency"
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("results/charts", exist_ok=True)

COMPETITORS = [("SamLowe/roberta-base-go_emotions", 1.0)]   # (hub id, temperature)

data = load_dataset("google-research-datasets/go_emotions", "simplified")
label_names = data["train"].features["labels"].feature.names
num_labels = len(label_names)
train_texts = list(data["train"]["text"])
val_texts = list(data["validation"]["text"])
test_texts = list(data["test"]["text"])
y_train = make_multi_hot(data["train"]["labels"], num_labels)
y_val = make_multi_hot(data["validation"]["labels"], num_labels)
y_test = make_multi_hot(data["test"]["labels"], num_labels)
latency_texts = test_texts[:100]


def get_probs(model, tokenizer, texts, temperature, batch_size=128):
    chunks = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], truncation=True, max_length=64,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(**enc).logits
        chunks.append(logits.float().cpu().numpy())
    return sigmoid(np.concatenate(chunks) / temperature)


def median_latency_ms(function):
    for text in latency_texts[:5]:
        function(text)
    times = []
    for text in latency_texts:
        start = time.perf_counter()
        function(text)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def score_hf(path, temperature):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if names[0].startswith("LABEL_"):
        order = list(range(num_labels))
    elif sorted(names) == sorted(label_names):
        order = [names.index(n) for n in label_names]
    else:
        print("Skipping", path, "(different label set)")
        return None
    result = {"params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
              "val_probs": None, "test_probs": None}
    if not latency_only:
        model.to(device)
        result["val_probs"] = get_probs(model, tokenizer, val_texts, temperature)[:, order]
        result["test_probs"] = get_probs(model, tokenizer, test_texts, temperature)[:, order]
    model = model.to("cpu").float()

    def one_text(text):
        enc = tokenizer([text], truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            model(**enc)

    result["latency_ms"] = median_latency_ms(one_text)
    return result


def score_tfidf():
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train_texts)
    model = OneVsRestClassifier(LogisticRegression(C=4, max_iter=1000, class_weight="balanced"), n_jobs=-1)
    model.fit(x_train, y_train)

    def one_text(text):
        model.predict_proba(vectorizer.transform([text]))

    return {"params_m": None,
            "val_probs": model.predict_proba(vectorizer.transform(val_texts)),
            "test_probs": model.predict_proba(vectorizer.transform(test_texts)),
            "latency_ms": median_latency_ms(one_text)}


def bootstrap_ci(y_true, y_pred, rounds=200):
    rng = np.random.RandomState(0)
    scores = []
    for _ in range(rounds):
        idx = rng.randint(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


rows = []
per_class = {}


def add_row(name, scored):
    row = {"name": name, "params_m": scored["params_m"], "latency_ms": round(scored["latency_ms"], 1)}
    if scored["test_probs"] is not None:
        val_probs = scored["val_probs"]
        test_probs = scored["test_probs"]
        row["macro_f1_at_0.5"] = float(f1_score(y_test, (test_probs >= 0.5).astype(int), average="macro", zero_division=0))
        best_threshold, best_score = 0.5, 0.0
        for threshold in np.arange(0.1, 0.71, 0.05):
            score = f1_score(y_val, predict_labels(val_probs, threshold), average="macro", zero_division=0)
            if score > best_score:
                best_score, best_threshold = score, float(threshold)
        preds = predict_labels(test_probs, best_threshold)
        low, high = bootstrap_ci(y_test, preds)
        row["threshold"] = best_threshold
        row["macro_f1"] = float(f1_score(y_test, preds, average="macro", zero_division=0))
        row["macro_f1_low"], row["macro_f1_high"] = low, high
        row["micro_f1"] = float(f1_score(y_test, preds, average="micro", zero_division=0))
        row["ekman7_macro_f1"] = float(f1_score(to_ekman(y_test, label_names), to_ekman(preds, label_names),
                                                average="macro", zero_division=0))
        row["ece"] = expected_calibration_error(test_probs, y_test)
        per_class[name] = f1_score(y_test, preds, average=None, zero_division=0).tolist()
    rows.append(row)
    print("done:", name)


if not latency_only:
    add_row("TF-IDF + Logistic Regression", score_tfidf())

euno_dir = get_model_dir(EMOTION_DIR, EMOTION_REPO)
with open(os.path.join(euno_dir, "euno_meta.json")) as f:
    euno_meta = json.load(f)
scored = score_hf(euno_dir, euno_meta["temperature"])
if scored is not None:
    add_row("Euno-1 emotion (ours)", scored)

for hub_id, temperature in COMPETITORS:
    scored = score_hf(hub_id, temperature)
    if scored is not None:
        add_row(hub_id, scored)

info = {"tag": tag, "latency_only": latency_only, "device": device, "cpu_count": os.cpu_count(),
        "processor": platform.processor(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
with open("results/bench_emotion_" + tag + ".json", "w") as f:
    json.dump({"info": info, "rows": rows, "per_class": per_class, "label_names": label_names}, f, indent=2)


def fmt(value, digits=3):
    return "-" if value is None else str(round(value, digits))


lines = ["Run: `" + tag + "` | accuracy device: " + device + " | latency: single message on CPU (" + str(os.cpu_count()) + " cores), median of 100", ""]
if latency_only:
    lines += ["| Model | Params (M) | CPU latency (ms) |", "|---|---|---|"]
    for r in rows:
        lines.append("| " + r["name"] + " | " + fmt(r["params_m"], 1) + " | " + fmt(r["latency_ms"], 1) + " |")
else:
    lines += ["| Model | Params (M) | Macro-F1 @0.5 | Macro-F1 (tuned, 95% CI) | Micro-F1 | Ekman-7 macro-F1 | ECE | CPU latency (ms) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = fmt(r["macro_f1"]) + " (" + fmt(r["macro_f1_low"]) + "-" + fmt(r["macro_f1_high"]) + ")"
        lines.append("| " + r["name"] + " | " + fmt(r["params_m"], 1) + " | " + fmt(r["macro_f1_at_0.5"]) + " | " + ci + " | "
                     + fmt(r["micro_f1"]) + " | " + fmt(r["ekman7_macro_f1"]) + " | " + fmt(r["ece"], 4) + " | " + fmt(r["latency_ms"], 1) + " |")
    lines += ["", "Protocol: same GoEmotions test split for all models. 'Tuned' = one global threshold chosen on the validation split, "
              "with at least one label per message. '@0.5' = fixed threshold 0.5, no fallback. ECE: lower is better."]
with open("results/bench_emotion_" + tag + ".md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

if not latency_only:
    names = [r["name"] for r in rows]
    short = [n.split("/")[-1] for n in names]
    macros = [r["macro_f1"] for r in rows]
    errors = [[r["macro_f1"] - r["macro_f1_low"] for r in rows], [r["macro_f1_high"] - r["macro_f1"] for r in rows]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(short, macros, yerr=errors, capsize=5, color=["#9aa4bf", "#7aa2f7", "#bb9af7", "#e0af68"][:len(rows)])
    ax.set_ylabel("Macro-F1 (28 labels, 95% CI)")
    ax.set_title("GoEmotions test: macro-F1")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig("results/charts/emotion_macro_f1_" + tag + ".png", dpi=160)

    fig, ax = plt.subplots(figsize=(8, 9))
    positions = np.arange(num_labels)
    height = 0.8 / max(1, len(per_class))
    for k, name in enumerate(per_class):
        ax.barh(positions + k * height, per_class[name], height=height, label=name.split("/")[-1])
    ax.set_yticks(positions + 0.4 - height / 2)
    ax.set_yticklabels(label_names)
    ax.invert_yaxis()
    ax.set_xlabel("F1")
    ax.set_title("Per-emotion F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/charts/emotion_per_class_" + tag + ".png", dpi=160)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for r in rows:
        ax.scatter(r["latency_ms"], r["macro_f1"], s=80)
        ax.annotate(r["name"].split("/")[-1], (r["latency_ms"], r["macro_f1"]), fontsize=8)
    ax.set_xlabel("CPU latency per message (ms)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Accuracy vs speed")
    fig.tight_layout()
    fig.savefig("results/charts/emotion_speed_vs_accuracy_" + tag + ".png", dpi=160)
print("Saved results/bench_emotion_" + tag + ".md/.json and charts")