import numpy as np
from euno.config import *

VALENCE_AROUSAL = {
    "admiration": (0.7, 0.2), "amusement": (0.7, 0.4), "anger": (-0.7, 0.8),
    "annoyance": (-0.5, 0.4), "approval": (0.5, 0.0), "caring": (0.6, -0.1),
    "confusion": (-0.2, 0.2), "curiosity": (0.3, 0.4), "desire": (0.4, 0.5),
    "disappointment": (-0.6, -0.3), "disapproval": (-0.5, 0.2), "disgust": (-0.7, 0.4),
    "embarrassment": (-0.5, 0.3), "excitement": (0.8, 0.8), "fear": (-0.7, 0.7),
    "gratitude": (0.8, 0.1), "grief": (-0.9, -0.3), "joy": (0.9, 0.5),
    "love": (0.9, 0.3), "nervousness": (-0.4, 0.6), "optimism": (0.6, 0.3),
    "pride": (0.7, 0.4), "realization": (0.1, 0.2), "relief": (0.5, -0.4),
    "remorse": (-0.6, -0.1), "sadness": (-0.8, -0.4), "surprise": (0.1, 0.7),
    "neutral": (0.0, 0.0),
}

EKMAN_GROUPS = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love",
            "optimism", "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}

def va_tables(label_names):
    valence = np.array([VALENCE_AROUSAL[name][0] for name in label_names])
    arousal = np.array([VALENCE_AROUSAL[name][1] for name in label_names])
    return valence, arousal

def to_ekman(y, label_names):
    new_y = np.zeros((y.shape[0], len(EKMAN_GROUPS)), dtype=int)
    for g, group_name in enumerate(EKMAN_GROUPS):
        index_list = [label_names.index(name) for name in EKMAN_GROUPS[group_name]]
        new_y[:, g] = y[:, index_list].max(axis=1)
    return new_y

def normalized_entropy(probs):
    weights = probs / (probs.sum() + 1e-9)
    entropy = -(weights * np.log(weights + 1e-12)).sum()
    return float(entropy / np.log(len(probs)))

def bucket_valence(v):
    if v <= -0.6:
        return "very negative"
    if v <= -0.2:
        return "negative"
    if v < 0.2:
        return "neutral"
    if v < 0.6:
        return "positive"
    return "very positive"

def bucket_arousal(a):
    if a < -0.15:
        return "low"
    if a < 0.35:
        return "medium"
    return "high"

def certainty_from_uncertainty(u):
    if u < UNCERTAIN_LOW:
        return "high"
    if u < UNCERTAIN_HIGH:
        return "medium"
    return "low"

def certainty_from_gold(num_labels):
    if num_labels == 1:
        return "high"
    if num_labels == 2:
        return "medium"
    return "low"

def make_header(emotion_names, valence, arousal, certainty):
    return ("[affect] emotions: " + ", ".join(emotion_names)
            + " | valence: " + bucket_valence(valence)
            + " | arousal: " + bucket_arousal(arousal)
            + " | certainty: " + certainty)

class AffectCore:
    """Two-timescale affect state: fast 'emotion' and slow 'mood'."""

    def __init__(self, label_names):
        self.valence_table, self.arousal_table = va_tables(label_names)
        self.reset()

    def reset(self):
        self.turns = 0
        self.emotion_v = 0.0
        self.emotion_a = 0.0
        self.mood_v = 0.0
        self.mood_a = 0.0

    def update(self, probs):
        weights = probs / (probs.sum() + 1e-9)
        obs_v = float((weights * self.valence_table).sum())
        obs_a = float((weights * self.arousal_table).sum())
        if self.turns == 0:
            self.emotion_v, self.emotion_a = obs_v, obs_a
            self.mood_v, self.mood_a = obs_v, obs_a
        else:
            self.emotion_v = EMOTION_DECAY * self.emotion_v + (1 - EMOTION_DECAY) * obs_v
            self.emotion_a = EMOTION_DECAY * self.emotion_a + (1 - EMOTION_DECAY) * obs_a
            self.mood_v = MOOD_DECAY * self.mood_v + (1 - MOOD_DECAY) * obs_v
            self.mood_a = MOOD_DECAY * self.mood_a + (1 - MOOD_DECAY) * obs_a
        self.turns += 1
        uncertainty = normalized_entropy(probs)
        return {
            "obs_v": obs_v, "obs_a": obs_a,
            "emotion_v": self.emotion_v, "emotion_a": self.emotion_a,
            "mood_v": self.mood_v, "mood_a": self.mood_a,
            "blend_v": BLEND_EMOTION * self.emotion_v + (1 - BLEND_EMOTION) * self.mood_v,
            "blend_a": BLEND_EMOTION * self.emotion_a + (1 - BLEND_EMOTION) * self.mood_a,
            "uncertainty": uncertainty,
            "certainty": certainty_from_uncertainty(uncertainty),
        }
