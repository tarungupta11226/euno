Run: `colab` | accuracy device: cuda | latency: single message on CPU (2 cores), median of 100

| Model | Params (M) | Macro-F1 @0.5 | Macro-F1 (tuned, 95% CI) | Micro-F1 | Ekman-7 macro-F1 | ECE | CPU latency (ms) |
|---|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | - | 0.452 | 0.46 (0.437-0.478) | 0.534 | 0.569 | 0.0544 | 4.5 |
| Euno-1 emotion (ours) | 124.7 | 0.437 | 0.472 (0.459-0.484) | 0.601 | 0.64 | 0.004 | 122.8 |
| SamLowe/roberta-base-go_emotions | 124.7 | 0.45 | 0.492 (0.477-0.508) | 0.577 | 0.628 | 0.0052 | 122.9 |

Protocol: same GoEmotions test split for all models. 'Tuned' = one global threshold chosen on the validation split, with at least one label per message. '@0.5' = fixed threshold 0.5, no fallback. ECE: lower is better.