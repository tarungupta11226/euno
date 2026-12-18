---
license: apache-2.0
language: en
base_model: FacebookAI/roberta-base
datasets:
- google-research-datasets/go_emotions
pipeline_tag: text-classification
tags:
- emotion
- multi-label
- euno
---

# euno-1-emotion-125m

Multi-label emotion classifier (28 GoEmotions labels) fine-tuned from RoBERTa-base, with temperature calibration.

- Demo: https://huggingface.co/spaces/originlabs-ai/euno-1-demo
- Code: https://github.com/tarungupta11226/euno

## Results (GoEmotions test set)
See the GitHub REPORT.md for the full benchmark against baselines.

## Results (GoEmotions test set)
See the GitHub REPORT.md for the full benchmark against baselines.

| Metric | Value |
|---|---|
| 28-label macro-F1 | 0.472 (tuned @ 0.30; 0.437 @ 0.50) |
| 28-label micro-F1 | 0.601 |
| 7-class (Ekman) macro-F1 | 0.640 |
| ECE after calibration | 0.004 |

`euno_meta.json` holds the calibration temperature and decision threshold used by the Euno code.

## Not intended for
Mental-health support, diagnosis or crisis handling.

## Limitations and biases
Reddit comments labeled by crowdworkers in India. Emotion labels are noisy and culturally dependent.

## Attribution
GoEmotions (Demszky et al., 2020, Apache 2.0); RoBERTa (Liu et al., MIT).