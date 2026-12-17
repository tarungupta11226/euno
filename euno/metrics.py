import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def make_multi_hot(label_lists, num_labels):
    y = np.zeros((len(label_lists), num_labels), dtype=int)
    for i, label_list in enumerate(label_lists):
        for label_id in label_list:
            y[i, label_id] = 1
    return y

def predict_labels(probs, threshold):
    preds = (probs >= threshold).astype(int)
    empty_rows = np.where(preds.sum(axis=1) == 0)[0]
    preds[empty_rows, probs[empty_rows].argmax(axis=1)] = 1
    return preds

def expected_calibration_error(probs, y, bins=10):
    p = probs.flatten()
    t = y.flatten()
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i < bins - 1:
            in_bin = (p >= edges[i]) & (p < edges[i + 1])
        else:
            in_bin = (p >= edges[i]) & (p <= edges[i + 1])
        if in_bin.sum() == 0:
            continue
        ece += in_bin.mean() * abs(t[in_bin].mean() - p[in_bin].mean())
    return float(ece)

