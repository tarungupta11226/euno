import csv
import sys
import collections
import numpy as np

tag = sys.argv[1] if len(sys.argv) > 1 else "colab"
key = {}
with open("results/human_rating_key_" + tag + ".csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        key[r["row_id"]] = r["system"]

scores = collections.defaultdict(list)
with open("results/human_rating_sheet_" + tag + ".csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["rating"].strip() != "":
            scores[key[r["row_id"]]].append(float(r["rating"]))

lines = ["| System | Mean rating (1-5) | Std | Ratings |", "|---|---|---|---|"]
for system in sorted(scores):
    values = scores[system]
    lines.append("| " + system + " | " + str(round(np.mean(values), 2)) + " | " + str(round(np.std(values), 2)) + " | " + str(len(values)) + " |")
text = "\n".join(lines)
print(text)
with open("results/human_ratings.md", "w", encoding="utf-8") as f:
    f.write(text)