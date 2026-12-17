import glob
import json
import os


def read(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def log_lines(path, keywords):
    found = []
    if os.path.exists(path):
        for line in read(path).splitlines():
            if any(word in line for word in keywords):
                found.append("    " + line.strip())
    return found


out = ["# Euno-1 results report", ""]

if os.path.exists("results/euno_emotion_results.json"):
    r = json.loads(read("results/euno_emotion_results.json"))
    out += ["## 1. Training result: emotion classifier", "",
            "- Base model: " + r["base_model"] + " (" + str(r["parameters_millions"]) + "M parameters)",
            "- Calibration temperature: " + str(round(r["temperature"], 2)) + ", decision threshold: " + str(round(r["threshold"], 2)),
            "- ECE before / after calibration: " + str(round(r["ece_before_calibration"], 4)) + " / " + str(round(r["ece_after_calibration"], 4)),
            "- Top-1 accuracy, all vs most-confident half: " + str(round(r["top1_accuracy_all"], 3)) + " / " + str(round(r["top1_accuracy_confident_half"], 3)),
            "- Does uncertainty predict errors? AUROC = " + str(round(r["uncertainty_error_auroc"], 3)) + " (0.5 = no signal)", ""]

out += ["## 2. Emotion benchmark vs baselines", ""]
for path in sorted(glob.glob("results/bench_emotion_*.md")):
    out += ["### " + os.path.basename(path), "", read(path), ""]
for path in sorted(glob.glob("results/charts/emotion_*.png")):
    out.append("![" + os.path.basename(path) + "](" + path + ")")

out += ["", "## 3. Chat benchmark", ""]
for path in sorted(glob.glob("results/bench_chat_*.md")):
    out += ["### " + os.path.basename(path), "", read(path), ""]
for path in sorted(glob.glob("results/charts/chat_*.png")):
    out.append("![" + os.path.basename(path) + "](" + path + ")")
if os.path.exists("results/human_ratings.md"):
    out += ["", "### Blind human ratings", "", read("results/human_ratings.md"), ""]
for path in sorted(glob.glob("results/chat_examples_*.md")):
    out += ["", read(path), ""]

out += ["## 4. Training details from logs", ""]
for name in ["gpu.txt", "01_train_emotion.log", "02_make_chat_data.log", "03_train_chat_lora.log"]:
    lines = log_lines("logs/" + name, ["Tesla", "NVIDIA", "Parameters:", "val macro-F1", "Best temperature", "Selected",
                                       "Usable training rows", "trainable params", "validation loss", "real"])
    out += ["### " + name, ""] + lines + [""]

out += ["## 5. Observations and limitations (write by hand)", "",
        "- Where does the classifier do well or badly? Which emotions are confused?",
        "- What did the chat metrics show about tuning vs prompting vs a bigger model?",
        "- Surprises, failures, odd replies.",
        "- Known limits: Reddit data, noisy labels, synthetic replies, keyword crisis detection, hand-made valence/arousal table."]

with open("REPORT.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Saved REPORT.md")