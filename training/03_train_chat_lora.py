import os
import sys
import json
import random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from euno.config import *

assert torch.cuda.is_available(), "Use a GPU runtime"
device = "cuda"
random.seed(1)
torch.manual_seed(1)
MAX_LEN = 384


def is_good(reply):
    words = len(reply.split())
    lowered = reply.lower()
    if words < 8 or words > 70:
        return False
    for bad in ["as an ai", "[affect]", "valence", "arousal", "certainty", "analysis"]:
        if bad in lowered:
            return False
    return True


rows = []
with open(CHAT_DATA_FILE, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if is_good(row["reply"]):
            rows.append(row)
print("Usable training rows:", len(rows))
random.shuffle(rows)
val_rows = rows[:max(50, len(rows) // 20)]
train_rows = rows[len(val_rows):]

tokenizer = AutoTokenizer.from_pretrained(CHAT_BASE)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


def build_example(row):
    system_text = SYSTEM_PROMPT + AFFECT_INSTRUCTIONS + "\n" + row["header"]
    messages = [{"role": "system", "content": system_text},
                {"role": "user", "content": row["user"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    reply_ids = tokenizer(row["reply"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    full_ids = (prompt_ids + reply_ids)[:MAX_LEN]
    labels = ([-100] * len(prompt_ids) + reply_ids)[:MAX_LEN]
    if all(tok == -100 for tok in labels):
        return None
    return {"input_ids": full_ids, "labels": labels}


train_examples = [e for e in (build_example(r) for r in train_rows) if e is not None]
val_examples = [e for e in (build_example(r) for r in val_rows) if e is not None]


def collate(examples):
    longest = max(len(e["input_ids"]) for e in examples)
    ids, masks, labels = [], [], []
    for e in examples:
        pad = longest - len(e["input_ids"])
        ids.append(e["input_ids"] + [tokenizer.pad_token_id] * pad)
        masks.append([1] * len(e["input_ids"]) + [0] * pad)
        labels.append(e["labels"] + [-100] * pad)
    return (torch.tensor(ids).to(device), torch.tensor(masks).to(device),
            torch.tensor(labels).to(device))


model = AutoModelForCausalLM.from_pretrained(CHAT_BASE, dtype=torch.float16).to(device)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora_config)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=CHAT_LR, weight_decay=0.01)
steps_per_epoch = len(train_examples) // (CHAT_BATCH * CHAT_ACCUM)
total_steps = steps_per_epoch * CHAT_EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
scaler = torch.amp.GradScaler("cuda")


def validation_loss():
    model.eval()
    total = 0.0
    count = 0
    for start in range(0, len(val_examples), 4):
        ids, masks, labels = collate(val_examples[start:start + 4])
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=masks, labels=labels).loss
        total += loss.item()
        count += 1
    model.train()
    return total / count


os.makedirs(CHAT_DIR, exist_ok=True)
best_val_loss = float("inf")
model.train()
for epoch in range(CHAT_EPOCHS):
    random.shuffle(train_examples)
    optimizer.zero_grad()
    batch_index = 0
    for start in range(0, len(train_examples) - CHAT_BATCH + 1, CHAT_BATCH):
        ids, masks, labels = collate(train_examples[start:start + CHAT_BATCH])
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(input_ids=ids, attention_mask=masks, labels=labels).loss / CHAT_ACCUM
        scaler.scale(loss).backward()
        batch_index += 1
        if batch_index % CHAT_ACCUM == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer_step = batch_index // CHAT_ACCUM
            if optimizer_step % 20 == 0:
                print("epoch", epoch + 1, "step", optimizer_step, "/", steps_per_epoch,
                      "loss", round(loss.item() * CHAT_ACCUM, 4))
    val_loss = validation_loss()
    print("=== epoch", epoch + 1, "validation loss:", round(val_loss, 4))
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        model.save_pretrained(CHAT_DIR)
        tokenizer.save_pretrained(CHAT_DIR)
        print("saved best LoRA adapter to", CHAT_DIR)

print("Done. Best validation loss:", round(best_val_loss, 4))