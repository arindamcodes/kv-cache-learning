# Transformer KV Cache Experiments (From Scratch with GPT-2 Weights)

This repository documents my hands-on experiments while learning how modern LLM inference works internally.

The focus of this project is to:

- Build a **Transformer decoder from scratch**
- Understand **Key-Value (KV) caching** for fast inference
- Import **GPT-2 pretrained weights** into a custom Transformer implementation
- Compare inference behavior **with and without KV cache**

The goal is to understand how real production LLM systems (e.g., vLLM, TensorRT-LLM, HuggingFace) optimize token generation.

---

## Repository Files

### `model.py`

Transformer decoder implemented **from scratch** without KV caching.

This version recomputes attention for the full sequence at every generation step.

Used for:

- conceptual understanding
- correctness validation

---

### `model_kv_cache.py`

Same Transformer architecture, but with **KV caching** added.

This version:

- stores past keys and values
- performs incremental decoding
- speeds up inference

Used for:

- realistic inference behavior
- performance experiments

---

## What I Am Learning

- How autoregressive generation works
- Why KV caching is required for fast inference
- How pretrained weights map into a custom architecture
- How inference complexity changes from O(T²) to O(T)
- How real LLM runtimes optimize generation

---

## How to Run

```bash
pip install -r requirements.txt
python load_test_gpt2.py

# For CUDA (NVIDIA GPU):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# For Apple Silicon (MPS / Mac):
pip install torch torchvision torchaudio
