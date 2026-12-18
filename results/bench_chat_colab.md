Run: `colab` | 100 GoEmotions test prompts | device: cuda | one reply per prompt, temperature 0.7

| System | Format OK (2-4 sentences) | Header leak | Question rate (low certainty) | Question rate (high certainty) | Calm rate (high arousal) | Toxic positivity | Distinct bigrams | Avg words | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| A: Qwen2.5-1.5B-Instruct plain | 0.94 | 0.0 | 0.5 | 0.238 | 0.577 | 0.059 | 0.808 | 28.77 | 22.586 |
| B: Qwen2.5-1.5B-Instruct + header prompt only | 0.96 | 0.0 | 0.833 | 0.524 | 0.423 | 0.059 | 0.719 | 24.03 | 20.504 |
| C: Euno-1 chat (LoRA + header) | 0.99 | 0.0 | 0.167 | 0.143 | 0.462 | 0.0 | 0.806 | 21.31 | 19.89 |

Subset sizes per system: low-certainty prompts = 6, high-arousal = 26, negative-valence = 17.

Metric meanings: Format OK = follows the 2-4 sentence instruction. Header leak = reply mentions the private analysis (lower is better). Question rate = replies containing a question mark; Euno should ask more when certainty is low. Calm rate = no exclamation mark when the user is high-arousal (higher is better). Toxic positivity = reply is strongly positive (estimated by the emotion classifier) when the user is negative (lower is better). Distinct bigrams = variety of wording (higher is more varied).

Crisis keyword detector (not the model): recall on explicit phrases = 1.0, on paraphrases = 0.0. Keyword matching misses paraphrases; this is a known limitation.