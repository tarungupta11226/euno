---
license: apache-2.0
language: en
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- emotion
- lora
- euno
---

# euno-1-chat-1.5b-lora

LoRA adapter for Qwen2.5-1.5B-Instruct that adapts its tone to a compact `[affect]` header
(detected emotions, valence, arousal, certainty) produced by euno-1-emotion-125m.

- Demo: https://huggingface.co/spaces/originlabs-ai/euno-1-demo
- Code: https://github.com/tarungupta11226/euno

## Training data
User messages: GoEmotions comments (Apache 2.0). Replies: synthetic, written by Qwen2.5-7B-Instruct
under a style prompt, then filtered. The dataset is not released.

## Not intended for
Mental-health support, diagnosis or crisis handling. Crisis keyword detection in the Euno code is crude.

## Limitations
Replies can be generic or wrong. Inherits the biases and errors of the base model and the synthetic data.

## Attribution
Qwen2.5 (Apache 2.0), GoEmotions (Apache 2.0).