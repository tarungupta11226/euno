import json
import os
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class EmotionClassifier:
    def __init__(self, model_dir):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        with open(os.path.join(model_dir, "euno_meta.json")) as f:
            meta = json.load(f)
        self.label_names = meta["label_names"]
        self.temperature = meta["temperature"]
        self.threshold = meta["threshold"]

        def predict(self, texts):
            enc = self.tokenizer(texts, truncation=True, max_length=64,
                                 padding=True, return_tensors="pt")
            with torch.no_grad():
                logits = self.model(**enc).logits
            return torch.sigmoid(logits / self.temperature).numpy()

        def top_emotions(self, probs, k=3):
            order = np.argsort(probs)[::-1]
            picked = []
            for i in order[:k]:
                if probs[i] >= self.threshold or len(picked) == 0:
                    picked.append((self.label_names[i], float(probs[i])))
                return picked