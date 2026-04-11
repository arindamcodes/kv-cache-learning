# Transformer KV Cache & Quantization Experiments (From Scratch with GPT-2 Weights)

This repository documents my hands-on experiments while learning how modern LLM inference works internally.

The focus of this project is to:

- Build a **Transformer decoder from scratch**
- Understand **Key-Value (KV) caching** for fast inference
- Import **GPT-2 pretrained weights** into a custom Transformer implementation
- Compare inference behavior **with and without KV cache**
- Experiment with **precision & quantization (fp32 → fp16 → int8)**

The goal is to understand how real production LLM systems (e.g., vLLM, TensorRT-LLM, HuggingFace) optimize both **speed and memory** during token generation.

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

### `load_test_gpt2.py`

Baseline benchmarking script.

This script:

- loads GPT-2 pretrained weights into custom model
- compares inference **with and without KV cache**
- measures:
  - latency
  - tokens/sec
  - memory usage

---

### `quantization_101.py`

Quantization experiments on top of the KV-cached model.

This script explores different data types:

- **fp32** (baseline)
- **fp16** using `model.half()`
- **int8 (weight-only quantization)** for Linear layers

In the int8 setup:

- Linear weights are stored as **int8**
- weights are **dequantized during forward pass**
- used primarily for **memory reduction (not speed)**

Used for:

- understanding quantization from scratch
- comparing memory vs speed tradeoffs

---

## What I Am Learning

- How autoregressive generation works
- Why KV caching is required for fast inference
- How pretrained weights map into a custom architecture
- How inference complexity changes from O(T²) to O(T)
- Difference between:
  - **compute optimization (KV cache)**
  - **memory optimization (quantization)**
- Why quantization does **not always improve speed**
- How real LLM runtimes optimize generation

---

## How to Run

```bash
pip install -r requirements.txt

# KV Cache experiments
python load_test_gpt2.py

# Quantization experiments
python quantization_101.py

# For CUDA (NVIDIA GPU):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# For Apple Silicon (MPS / Mac):
pip install torch torchvision torchaudio