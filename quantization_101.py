# Here we will import the model with KV caching and do experiments with quantization. We will use the 4-bit quantization method for this purpose.

import time
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import copy

from model_kv_cache import TransformerDecoder
from model_kv_cache import d_model, n_head, d_k, n_layer

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:    
    device = "cpu"
    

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
        torch.mps.empty_cache()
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

    if device == "mps":
        allocated = torch.mps.current_allocated_memory() / 1024**2
        reserved = torch.mps.driver_allocated_memory() / 1024**2
        return {
            "allocated": allocated,
            "reserved": reserved,
            "peak": reserved,
        }

    return {
        "allocated": 0.0,
        "reserved": 0.0,
        "peak": 0.0,
    }
    

def print_device_memory_stats():
    stats = get_device_memory_stats()
    print("\nDevice Memory Usage:")
    print(f"Allocated:{stats['allocated']:.2f} MB")
    print(f"Reserved:{stats['reserved']:.2f} MB")
    print(f"Peak:{stats['peak']:.2f} MB")
    

def cleanup_device():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
        torch.mps.synchronize()
        

def get_model_storage_memory_mb(model):
    total_bytes = 0

    for p in model.parameters():
        total_bytes += p.numel() * p.element_size()

    for b in model.buffers():
        total_bytes += b.numel() * b.element_size()

    return total_bytes / 1024**2

@torch.no_grad()
def load_gpt2_weights_into_custom_model(
    custom_model: torch.nn.Module,
    model_name: str = "gpt2",
):
    hf_model = GPT2LMHeadModel.from_pretrained(model_name, local_files_only=True)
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

        c_attn_w = hf_state[f"transformer.h.{i}.attn.c_attn.weight"].t()
        c_attn_b = hf_state[f"transformer.h.{i}.attn.c_attn.bias"]

        q_w, k_w, v_w = torch.split(c_attn_w, d_model, dim=0)
        q_b, k_b, v_b = torch.split(c_attn_b, d_model, dim=0)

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

        custom_state[f"blocks.{i}.att.out_proj.weight"].copy_(
            hf_state[f"transformer.h.{i}.attn.c_proj.weight"].t()
        )
        custom_state[f"blocks.{i}.att.out_proj.bias"].copy_(
            hf_state[f"transformer.h.{i}.attn.c_proj.bias"]
        )

        custom_state[f"blocks.{i}.ffn.fc1.weight"].copy_(
            hf_state[f"transformer.h.{i}.mlp.c_fc.weight"].t()
        )
        custom_state[f"blocks.{i}.ffn.fc1.bias"].copy_(
            hf_state[f"transformer.h.{i}.mlp.c_fc.bias"]
        )

        custom_state[f"blocks.{i}.ffn.fc2.weight"].copy_(
            hf_state[f"transformer.h.{i}.mlp.c_proj.weight"].t()
        )
        custom_state[f"blocks.{i}.ffn.fc2.bias"].copy_(
            hf_state[f"transformer.h.{i}.mlp.c_proj.bias"]
        )

    custom_model.load_state_dict(custom_state)
    return custom_model


def cast_model_precision(model, precision):
    if precision == "fp16":
        return model.half()
    if precision == "fp32":
        return model.float()
    raise ValueError(f"Unsupported precision: {precision}")


def quantize_tensor_per_tensor_symmetric(weight: torch.Tensor):
    weight_fp32 = weight.detach().float()
    max_abs = weight_fp32.abs().max()
    
    if max_abs.item() == 0:
        # special case for all-zero tensor to avoid division by zero
        scale = torch.tensor(1.0, dtype=torch.float32, device=weight.device)
        q_weight = torch.zeros_like(weight_fp32, dtype=torch.int8)
        return q_weight, scale
    
    scale = max_abs / 127.0
    q_weight = torch.clamp(
        torch.round(weight_fp32 / scale),
        min=-128,
        max=128,
    ).to(torch.int8)
    
    return q_weight, scale

# Quantization only Linear layer weights for simplicity
class QuantizedLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        
        q_weight, scale = quantize_tensor_per_tensor_symmetric(linear.weight)
        
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale.cpu())
        
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().float().cpu())
        else:
            self.bias = None
            
    def forward(self, x):
        weight = self.q_weight.to(x.device).float() * self.scale.to(x.device)
        bias = self.bias.to(x.device) if self.bias is not None else None
        
        if x.dtype == torch.float16:
            weight = weight.to(torch.float16)
            bias = bias.to(torch.float16) if bias is not None else None

        return F.linear(x, weight, bias)
    

def replace_linear_with_int8(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, QuantizedLinear(child))
        else:
            replace_linear_with_int8(child)
            

def prepare_model_variant(base_model, variant):
    model = copy.deepcopy(base_model)

    if variant == "fp32":
        model = model.float()

    elif variant == "fp16":
        model = model.half()

    elif variant == "int8":
        model = model.float()
        replace_linear_with_int8(model)

    else:
        raise ValueError(f"Unsupported variant: {variant}")

    model = model.to(device)
    model.eval()
    return model

@torch.no_grad()
def generate_streaming(model, tokenizer, prompt, max_new_tokens):
    idx = tokenizer.encode(prompt, return_tensors="pt").to(device)
    print("\nStreaming output:")
    print(prompt, end="", flush=True)

    kv_cache = {}
    generated_tokens = 0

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

        # keep softmax in fp32 for numerical stability
        probs = torch.softmax(logits.float(), dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)
        generated_tokens += 1

        token_text = tokenizer.decode(next_token[0])
        print(token_text, end="", flush=True)

    return generated_tokens

@torch.no_grad()
def benchmark_variant(
    base_model: nn.Module,
    tokenizer: GPT2Tokenizer,
    prompt: str,
    max_new_tokens: int,
    variant: str,
):
    print("\n" + "=" * 70)
    print(f"Testing KV cache with {variant}")
    print("=" * 70)

    model = prepare_model_variant(base_model, variant)

    model_storage_mb = get_model_storage_memory_mb(model)
    first_tensor = next(model.parameters(), None)
    if first_tensor is not None:
        print(f"First parameter dtype : {first_tensor.dtype}")
    else:
        print("First parameter dtype : no parameters found")
    print(f"Model storage memory  : {model_storage_mb:.2f} MB")

    reset_device_peak_stats()
    sync_device()

    start = time.perf_counter()
    generated_tokens = generate_streaming(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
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

    result = {
        "variant": variant,
        "elapsed": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "memory_peak": memory_stats["peak"],
        "model_storage_mb": model_storage_mb,
    }

    del model
    cleanup_device()

    return result


def print_comparison_table(results):
    print("\n" + "=" * 100)
    print("FP32 vs FP16 vs INT8 (WEIGHT-ONLY) WITH KV CACHE")
    print("=" * 100)

    print(
        f"{'Variant':<18}"
        f"{'Time(s)':<14}"
        f"{'Tok/s':<14}"
        f"{'Peak MB':<16}"
        f"{'Model MB':<16}"
    )
    print("-" * 100)

    for r in results:
        print(
            f"{r['variant']:<18}"
            f"{r['elapsed']:<14.4f}"
            f"{r['tokens_per_sec']:<14.2f}"
            f"{r['memory_peak']:<16.2f}"
            f"{r['model_storage_mb']:<16.2f}"
        )

    result_map = {r["variant"]: r for r in results}

    if "fp32" in result_map and "fp16" in result_map:
        fp32 = result_map["fp32"]
        fp16 = result_map["fp16"]
        print("\nFP16 summary:")
        print(
            f"Speedup vs fp32     : {fp16['tokens_per_sec'] / fp32['tokens_per_sec']:.2f}x"
        )
        print(
            f"Model size reduction: {fp32['model_storage_mb'] / fp16['model_storage_mb']:.2f}x"
        )

    if "fp32" in result_map and "int8" in result_map:
        fp32 = result_map["fp32"]
        int8 = result_map["int8"]
        print("\nINT8 summary:")
        print(
            f"Speedup vs fp32     : {int8['tokens_per_sec'] / fp32['tokens_per_sec']:.2f}x"
        )
        print(
            f"Model size reduction: {fp32['model_storage_mb'] / int8['model_storage_mb']:.2f}x"
        )
        print(
            "Note: this int8 version dequantizes inside forward, "
            "so size reduction is real, but speedup is backend-dependent."
        )


if __name__ == "__main__":
    tokenizer = GPT2Tokenizer.from_pretrained(
        "gpt2",
        local_files_only=True,
    )

    base_model = TransformerDecoder()
    base_model = load_gpt2_weights_into_custom_model(
        base_model,
        model_name="gpt2",
    )
    base_model.eval()

    prompt = "train a neural net in pytorch to"
    max_new_tokens = 100

    results = []

    results.append(
        benchmark_variant(
            base_model=base_model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            variant="fp32",
        )
    )

    if device != "cpu":
        results.append(
            benchmark_variant(
                base_model=base_model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                variant="fp16",
            )
        )
    else:
        print("\nSkipping fp16 on CPU.")

    results.append(
        benchmark_variant(
            base_model=base_model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            variant="int8",
        )
    )

    print_comparison_table(results)

    del base_model
    del tokenizer
    cleanup_device()