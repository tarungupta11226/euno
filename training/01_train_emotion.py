import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score, roc_auc_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from euno.config import *
from euno.affect import to_ekman, normalized_entropy
from euno.metrics import sigmoid, make_multi_hot, predict_labels, expected_calibration_error

torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print("Device:", device)

data = load_dataset("google-research-datasets/go_emotions", "simplified")
label_names = data["train"].features["labels"].feature.names
num_labels = len(label_names)
train_texts = list(data["train"]["text"])
val_texts = list(data["validation"]["text"])
test_texts = list(data["test"]["text"])
y_train = make_multi_hot(data["train"]["labels"], num_labels)
y_val = make_multi_hot(data["validation"]["labels"], num_labels)
y_test = make_multi_hot(data["test"]["labels"], num_labels)

if EMOTION_SOFT_LABELS:
    raw = load_dataset("google-research-datasets/go_emotions", "raw")["train"]
    raw_df = raw.select_columns(["id", "example_very_unclear"] + label_names).to_pandas()
    raw_df = raw_df[~raw_df["example_very_unclear"]]
    soft_table = raw_df.groupby("id")[label_names].mean()
    position = {comment_id: k for k, comment_id in enumerate(soft_table.index)}
    soft_values = soft_table.values.astype(np.float32)
    y_train = y_train.astype(np.float32)
    for i, comment_id in enumerate(data["train"]["id"]):
        if comment_id in position:
            y_train[i] = soft_values[position[comment_id]]
    print("Using soft labels from the raw split")

tokenizer = AutoTokenizer.from_pretrained(EMOTION_BASE)
model = AutoModelForSequenceClassification.from_pretrained(
    EMOTION_BASE, num_labels=num_labels, problem_type="multi_label_classification",
    id2label={i: name for i, name in enumerate(label_names)},
    label2id={name: i for i, name in enumerate(label_names)}).to(device)
num_params = sum(p.numel() for p in model.parameters())
print("Parameters:", round(num_params / 1e6, 1), "M")

def get_logits(texts, batch_size=128):
    model.eval()
    chunks = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], truncation=True, max_length=64,
                        padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks)

def bce(logits, y, temperature):
    p = np.clip(sigmoid(logits / temperature), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

optimizer = torch.optim.AdamW(model.parameters(), lr=EMOTION_LR, weight_decay=0.01)
steps_per_epoch = (len(train_texts) + EMOTION_BATCH - 1) // EMOTION_BATCH
total_steps = steps_per_epoch * EMOTION_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
loss_fn = torch.nn.BCEWithLogitsLoss()
os.makedirs(EMOTION_DIR, exist_ok=True)
best_val = -1.0

for epoch in range(EMOTION_EPOCHS):
    model.train()
    order = np.random.permutation(len(train_texts))
    for step, start in enumerate(range(0, len(order), EMOTION_BATCH)):
        idx = order[start:start + EMOTION_BATCH]
        enc = tokenizer([train_texts[i] for i in idx], truncation=True, max_length=64,
                        padding=True, return_tensors="pt").to(device)
        labels = torch.tensor(y_train[idx], dtype=torch.float32).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logits = model(**enc).logits
        loss = loss_fn(logits.float(), labels)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()
        if step % 200 == 0:
            print("epoch", epoch + 1, "step", step, "/", steps_per_epoch, "loss", round(loss.item(), 4))
    val_probs = sigmoid(get_logits(val_texts))
    val_f1 = f1_score(y_val, predict_labels(val_probs, 0.3), average="macro", zero_division=0)
    print("=== epoch", epoch + 1, "val macro-F1 (threshold 0.3):", round(val_f1, 4))
    if val_f1 > best_val:
        best_val = val_f1
        model.save_pretrained(EMOTION_DIR)
        tokenizer.save_pretrained(EMOTION_DIR)
        print("saved best model")

model = AutoModelForSequenceClassification.from_pretrained(EMOTION_DIR).to(device)
val_logits = get_logits(val_texts)
test_logits = get_logits(test_texts)

best_temp = 1.0
best_loss = 999.0
for temperature in np.arange(0.5, 3.01, 0.1):
    loss_value = bce(val_logits, y_val, temperature)
    if loss_value < best_loss:
        best_loss = loss_value
        best_temp = float(temperature)
print("Best temperature:", round(best_temp, 2))

val_probs = sigmoid(val_logits / best_temp)
test_probs_raw = sigmoid(test_logits)
test_probs = sigmoid(test_logits / best_temp)

best_threshold = 0.3
best_score = 0.0
for threshold in np.arange(0.1, 0.71, 0.05):
    score = f1_score(y_val, predict_labels(val_probs, threshold), average="macro", zero_division=0)
    if score > best_score:
        best_score = score
        best_threshold = float(threshold)

test_preds = predict_labels(test_probs, best_threshold)
macro_28 = f1_score(y_test, test_preds, average="macro", zero_division=0)
micro_28 = f1_score(y_test, test_preds, average="micro", zero_division=0)
macro_7 = f1_score(to_ekman(y_test, label_names), to_ekman(test_preds, label_names),
                   average="macro", zero_division=0)

uncertainty = np.array([normalized_entropy(p) for p in test_probs])
top1 = test_probs.argmax(axis=1)
top1_correct = y_test[np.arange(len(top1)), top1] == 1
auroc = roc_auc_score((~top1_correct).astype(int), uncertainty)
confident_half = np.argsort(uncertainty)[:len(uncertainty) // 2]

results = {
    "base_model": EMOTION_BASE, "parameters_millions": round(num_params / 1e6, 1),
    "temperature": best_temp, "threshold": best_threshold,
    "test_macro_f1_28": float(macro_28), "test_micro_f1_28": float(micro_28),
    "test_macro_f1_ekman7": float(macro_7),
    "ece_before_calibration": expected_calibration_error(test_probs_raw, y_test),
    "ece_after_calibration": expected_calibration_error(test_probs, y_test),
    "top1_accuracy_all": float(top1_correct.mean()),
    "top1_accuracy_confident_half": float(top1_correct[confident_half].mean()),
    "uncertainty_error_auroc": float(auroc),
}
print(json.dumps(results, indent=2))

sanity_texts = [
    "I failed my exam and I feel awful",
    "I'm so excited, I finally got the job!",
    "This keeps breaking and I am furious",
]
sanity_probs = sigmoid(get_logits(sanity_texts) / best_temp)
print("\nSanity check:")
for text, p in zip(sanity_texts, sanity_probs):
    top_idx = np.argsort(p)[::-1][:3]
    top_str = ", ".join(f"{label_names[i]} ({p[i]:.2f})" for i in top_idx)
    print(f"  {text} -> {top_str}")

meta = {"label_names": label_names, "temperature": best_temp,
        "threshold": best_threshold, "results": results}
with open(os.path.join(EMOTION_DIR, "euno_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
os.makedirs("results", exist_ok=True)
with open("results/euno_emotion_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Done. Model saved to", EMOTION_DIR)