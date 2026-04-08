import time
import gc
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from model import (
    TransformerDecoder as TransformerDecoderNoCache,
    d_model,
    n_head,
    d_k,
    n_layer,
    context_len,
)

from model_kv_cache import (
    TransformerDecoder as TransformerDecoderKV,
)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")
PRECISION = "fp16"   # "fp32" or "fp16"

if PRECISION == "fp16" and device == "cpu":
    print("Warning: fp16 on CPU is usually not a good idea. Falling back to fp32.")
    PRECISION = "fp32"


def get_model_dtype():
    if PRECISION == "fp16":
        return torch.float16
    return torch.float32


MODEL_DTYPE = get_model_dtype()


def maybe_cast_model(model):
    if PRECISION == "fp16":
        return model.half()
    return model.float()


def sync_device():
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_device_peak_stats():
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def get_device_memory_stats():
    if device == "cuda":
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2

        return {
            "allocated": allocated,
            "reserved": reserved,
            "peak": peak,
        }

    elif device == "mps":
        allocated = torch.mps.current_allocated_memory() / 1024**2
        reserved = torch.mps.driver_allocated_memory() / 1024**2

        return {
            "allocated": allocated,
            "reserved": reserved,
            "peak": reserved,
        }

    else:
        return {
            "allocated": 0,
            "reserved": 0,
            "peak": 0,
        }


def print_device_memory_stats():
    stats = get_device_memory_stats()

    print("\nDevice Memory Usage:")
    print(f"Allocated : {stats['allocated']:.2f} MB")
    print(f"Reserved  : {stats['reserved']:.2f} MB")
    print(f"Peak      : {stats['peak']:.2f} MB")


def cleanup_gpu():
    print("\nCleaning up device memory...")

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()

    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        torch.mps.synchronize()

    print("Device memory cleanup complete.")


def get_model_storage_memory_mb(model):
    total_bytes = 0

    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()

    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()

    return total_bytes / 1024**2


def print_model_storage_memory(model, label="model"):
    mem_mb = get_model_storage_memory_mb(model)
    print(f"{label} storage memory: {mem_mb:.2f} MB")


@torch.no_grad()
def load_gpt2_weights_into_custom_model(custom_model, model_name="gpt2"):
    hf_model = GPT2LMHeadModel.from_pretrained(model_name)
    hf_model.eval()

    hf_state = hf_model.state_dict()
    custom_state = custom_model.state_dict()

    custom_state["token_embed_proj.weight"].copy_(
        hf_state["transformer.wte.weight"]
    )

    custom_state["pos_embed.weight"].copy_(
        hf_state["transformer.wpe.weight"]
    )

    custom_state["ln_final.weight"].copy_(
        hf_state["transformer.ln_f.weight"]
    )

    custom_state["ln_final.bias"].copy_(
        hf_state["transformer.ln_f.bias"]
    )

    if "lm_head.weight" in custom_state:
        custom_state["lm_head.weight"].copy_(
            hf_state["lm_head.weight"]
        )

    for i in range(n_layer):
        custom_state[f"blocks.{i}.ln1.weight"].copy_(
            hf_state[f"transformer.h.{i}.ln_1.weight"]
        )

        custom_state[f"blocks.{i}.ln1.bias"].copy_(
            hf_state[f"transformer.h.{i}.ln_1.bias"]
        )

        custom_state[f"blocks.{i}.ln2.weight"].copy_(
            hf_state[f"transformer.h.{i}.ln_2.weight"]
        )

        custom_state[f"blocks.{i}.ln2.bias"].copy_(
            hf_state[f"transformer.h.{i}.ln_2.bias"]
        )

        c_attn_w = hf_state[
            f"transformer.h.{i}.attn.c_attn.weight"
        ].t()

        c_attn_b = hf_state[
            f"transformer.h.{i}.attn.c_attn.bias"
        ]

        q_w, k_w, v_w = torch.split(
            c_attn_w,
            d_model,
            dim=0,
        )

        q_b, k_b, v_b = torch.split(
            c_attn_b,
            d_model,
            dim=0,
        )

        q_w_heads = torch.split(q_w, d_k, dim=0)
        k_w_heads = torch.split(k_w, d_k, dim=0)
        v_w_heads = torch.split(v_w, d_k, dim=0)

        q_b_heads = torch.split(q_b, d_k, dim=0)
        k_b_heads = torch.split(k_b, d_k, dim=0)
        v_b_heads = torch.split(v_b, d_k, dim=0)

        for h in range(n_head):
            custom_state[
                f"blocks.{i}.att.heads.{h}.query_proj.weight"
            ].copy_(q_w_heads[h])

            custom_state[
                f"blocks.{i}.att.heads.{h}.query_proj.bias"
            ].copy_(q_b_heads[h])

            custom_state[
                f"blocks.{i}.att.heads.{h}.key_proj.weight"
            ].copy_(k_w_heads[h])

            custom_state[
                f"blocks.{i}.att.heads.{h}.key_proj.bias"
            ].copy_(k_b_heads[h])

            custom_state[
                f"blocks.{i}.att.heads.{h}.value_proj.weight"
            ].copy_(v_w_heads[h])

            custom_state[
                f"blocks.{i}.att.heads.{h}.value_proj.bias"
            ].copy_(v_b_heads[h])

        custom_state[
            f"blocks.{i}.att.out_proj.weight"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.attn.c_proj.weight"
            ].t()
        )

        custom_state[
            f"blocks.{i}.att.out_proj.bias"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.attn.c_proj.bias"
            ]
        )

        custom_state[
            f"blocks.{i}.ffn.fc1.weight"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.mlp.c_fc.weight"
            ].t()
        )

        custom_state[
            f"blocks.{i}.ffn.fc1.bias"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.mlp.c_fc.bias"
            ]
        )

        custom_state[
            f"blocks.{i}.ffn.fc2.weight"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.mlp.c_proj.weight"
            ].t()
        )

        custom_state[
            f"blocks.{i}.ffn.fc2.bias"
        ].copy_(
            hf_state[
                f"transformer.h.{i}.mlp.c_proj.bias"
            ]
        )

    custom_model.load_state_dict(custom_state)

    print(
        f"Loaded {model_name} weights into "
        f"{custom_model.__class__.__name__}"
    )

    return custom_model, hf_model


@torch.no_grad()
def generate_stream_no_cache(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
):
    idx = tokenizer.encode(
        prompt,
        return_tensors="pt"
    ).to(device)

    print("\nStreaming output:")
    print(prompt, end="", flush=True)

    generated_tokens = 0

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        # softmax in fp32 for numerical stability
        probs = torch.softmax(
            logits.float(),
            dim=-1
        )

        next_token = torch.multinomial(
            probs,
            num_samples=1
        )

        idx = torch.cat(
            (idx, next_token),
            dim=1
        )

        generated_tokens += 1

        token_text = tokenizer.decode(
            next_token[0]
        )

        print(token_text, end="", flush=True)

    return generated_tokens


@torch.no_grad()
def generate_stream_kv_cache(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
):
    idx = tokenizer.encode(
        prompt,
        return_tensors="pt"
    ).to(device)

    print("\nStreaming output:")
    print(prompt, end="", flush=True)

    generated_tokens = 0
    kv_cache = {}

    for step in range(max_new_tokens):
        if step == 0:
            logits, _ = model(
                idx,
                kv_cache=kv_cache,
                use_cache=True,
            )
        else:
            logits, _ = model(
                idx[:, -1:],
                kv_cache=kv_cache,
                use_cache=True,
            )

        logits = logits[:, -1, :]

        # softmax in fp32 for numerical stability
        probs = torch.softmax(
            logits.float(),
            dim=-1
        )

        next_token = torch.multinomial(
            probs,
            num_samples=1
        )

        idx = torch.cat(
            (idx, next_token),
            dim=1
        )

        generated_tokens += 1

        token_text = tokenizer.decode(
            next_token[0]
        )

        print(token_text, end="", flush=True)

    return generated_tokens


@torch.no_grad()
def test_generation(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
    use_kv_cache,
    label,
):
    model.eval()

    print("\n" + "=" * 70)
    print(f"Testing: {label}")
    print("=" * 70)

    model_storage_mb = get_model_storage_memory_mb(model)
    print(f"Model storage memory: {model_storage_mb:.2f} MB")
    print(f"Model dtype         : {MODEL_DTYPE}")

    reset_device_peak_stats()
    sync_device()

    start = time.perf_counter()

    if use_kv_cache:
        generated_tokens = generate_stream_kv_cache(
            model,
            tokenizer,
            prompt,
            max_new_tokens,
        )
    else:
        generated_tokens = generate_stream_no_cache(
            model,
            tokenizer,
            prompt,
            max_new_tokens,
        )

    sync_device()

    end = time.perf_counter()
    elapsed = end - start
    tokens_per_sec = generated_tokens / elapsed

    memory_stats = get_device_memory_stats()

    print("\nPerformance:")
    print(f"Time taken : {elapsed:.4f} sec")
    print(f"Tokens/sec : {tokens_per_sec:.2f}")
    print_device_memory_stats()

    return {
        "label": label,
        "use_kv_cache": use_kv_cache,
        "elapsed": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "memory_peak": memory_stats["peak"],
        "model_storage_mb": model_storage_mb,
    }


# Comparison table function
def print_comparison_table(results):
    print("\n" + "=" * 115)
    print("FINAL COMPARISON")
    print("=" * 115)

    print(
        f"{'Model':<32}"
        f"{'KV':<6}"
        f"{'Time(s)':<12}"
        f"{'Tok/s':<12}"
        f"{'Peak MB':<14}"
        f"{'Model MB':<14}"
    )

    print("-" * 115)

    for r in results:
        print(
            f"{r['label']:<32}"
            f"{str(r['use_kv_cache']):<6}"
            f"{r['elapsed']:<12.4f}"
            f"{r['tokens_per_sec']:<12.2f}"
            f"{r['memory_peak']:<14.2f}"
            f"{r['model_storage_mb']:<14.2f}"
        )


if __name__ == "__main__":
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    # Build on CPU first
    model_no_cache = TransformerDecoderNoCache()
    model_no_cache, hf_model = load_gpt2_weights_into_custom_model(
        model_no_cache
    )
    model_no_cache = maybe_cast_model(model_no_cache)
    model_no_cache = model_no_cache.to(device)

    model_kv_cache = TransformerDecoderKV()
    model_kv_cache, _ = load_gpt2_weights_into_custom_model(
        model_kv_cache
    )
    model_kv_cache = maybe_cast_model(model_kv_cache)
    model_kv_cache = model_kv_cache.to(device)

    print_model_storage_memory(model_no_cache, "model_no_cache")
    print_model_storage_memory(model_kv_cache, "model_kv_cache")

    prompt = "train a neural net in pytorch to"  # You can change this prompt to test different inputs
    max_new_tokens = 100

    results = []

    results.append(
        test_generation(
            model_no_cache,
            tokenizer,
            prompt,
            max_new_tokens,
            use_kv_cache=False,
            label=f"no_cache_model_{PRECISION}",
        )
    )

    results.append(
        test_generation(
            model_kv_cache,
            tokenizer,
            prompt,
            max_new_tokens,
            use_kv_cache=True,
            label=f"kv_cache_model_{PRECISION}",
        )
    )

    print_comparison_table(results)
    
    del model_no_cache
    del model_kv_cache
    del hf_model
    del tokenizer

    cleanup_gpu()