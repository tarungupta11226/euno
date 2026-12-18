Run: `laptop` | 10 GoEmotions test prompts | device: cpu | one reply per prompt, temperature 0.7

| System | Format OK (2-4 sentences) | Header leak | Question rate (low certainty) | Question rate (high certainty) | Calm rate (high arousal) | Toxic positivity | Distinct bigrams | Avg words | Tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| A: Qwen2.5-1.5B-Instruct plain | 0.7 | 0.0 | 0.0 | 0.667 | 0.6 | 0.0 | 0.932 | 40.8 | 3.535 |
| B: Qwen2.5-1.5B-Instruct + header prompt only | 1.0 | 0.0 | 1.0 | 0.333 | 0.4 | 0.0 | 0.921 | 28.9 | 2.51 |
| C: Euno-1 chat (LoRA + header) | 1.0 | 0.0 | 0.0 | 0.333 | 0.4 | 0.0 | 0.987 | 23.5 | 2.693 |

Subset sizes per system: low-certainty prompts = 1, high-arousal = 5, negative-valence = 1.

Metric meanings: Format OK = follows the 2-4 sentence instruction. Header leak = reply mentions the private analysis (lower is better). Question rate = replies containing a question mark; Euno should ask more when certainty is low. Calm rate = no exclamation mark when the user is high-arousal (higher is better). Toxic positivity = reply is strongly positive (estimated by the emotion classifier) when the user is negative (lower is better). Distinct bigrams = variety of wording (higher is more varied).

Crisis keyword detector (not the model): recall on explicit phrases = 1.0, on paraphrases = 0.0. Keyword matching misses paraphrases; this is a known limitation.