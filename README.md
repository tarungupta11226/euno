# Euno-1

[**Live Demo (Hugging Face Space)**](https://huggingface.co/spaces/originlabs-ai/euno-1-demo) ·
[**Emotion Model (125M)**](https://huggingface.co/originlabs-ai/euno-1-emotion-125m) ·
[**Chat LoRA (1.5B)**](https://huggingface.co/originlabs-ai/euno-1-chat-1.5b-lora) ·
[**Benchmark Report**](REPORT.md)

Open-source emotion-aware chat: a calibrated emotion classifier (125M), a two-timescale
affect state, and a LoRA-tuned Qwen2.5-1.5B that adapts its tone.

**Try it:** https://huggingface.co/spaces/originlabs-ai/euno-1-chat-1.5b-lora

![Euno-1 live demo](docs/demo.png)

Try it in your browser: https://huggingface.co/spaces/originlabs-ai/euno-1-demo

## Models
- https://huggingface.co/originlabs-ai/euno-1-emotion-125m
- https://huggingface.co/originlabs-ai/euno-1-chat-1.5b-lora

## Run locally
```bash
git clone https://github.com/tarungupta1226/euno.git
cd euno
pip install -r requirements.txt
python app/app.py
```
Models download automatically from Hugging Face on first run. Edit `HF_USER` in `euno/config.py` first.

## Results and benchmarks
See [REPORT.md](REPORT.md). Reproduce with the scripts in `training/` and `benchmark/`.

## Limitations
Not a mental-health tool. Trained on Reddit text with noisy labels and synthetic replies.

## License
Apache 2.0. See LICENSE and NOTICE.