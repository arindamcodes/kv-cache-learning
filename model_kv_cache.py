import torch 
import torch.nn as nn
import torch.nn.functional as F 


# Lets use GPT2 config for our model
GPT2 = True
vocab_size = 50257 # size of the vocabulary 
d_model = embed_dim = 768 # embedding dimension
n_head = 12 # number of attention heads
n_layer = 12 # number of transformer blocks
d_k = head_dim = d_model // n_head # single head dimension
context_len = seq_len = 1024 # sequence length
B = batch_size = 1 # batch size

test_run = False # Set to True to run a test forward pass through the model


class SingleHeadAttention(nn.Module):
    def __init__(self, layer_idx, head_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_idx = head_idx
        self.query_proj = nn.Linear(d_model, d_k)
        self.key_proj = nn.Linear(d_model, d_k)
        self.value_proj = nn.Linear(d_model, d_k)

    def forward(self, x, kv_cache=None, use_cache=False):
        B, T, C = x.shape

        Q = self.query_proj(x)
        K = self.key_proj(x)
        V = self.value_proj(x)

        past_len = 0

        if use_cache and kv_cache is not None:
            cache_key = f"layer_{self.layer_idx}_head_{self.head_idx}"
            if cache_key in kv_cache:
                past_k, past_v = kv_cache[cache_key]
                past_len = past_k.shape[1]
                K = torch.cat([past_k, K], dim=1)
                V = torch.cat([past_v, V], dim=1)
            kv_cache[cache_key] = (K, V)

        T_total = K.shape[1]

        att = Q @ K.transpose(1, 2)
        att = att / (d_k ** 0.5)

        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
        k_pos = torch.arange(T_total, device=x.device).unsqueeze(0)
        mask = k_pos <= q_pos
        att = att.masked_fill(~mask, float("-inf"))

        probs = F.softmax(att, dim=-1)
        z = probs @ V
        return z
        

class MultiHeadAttention(nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.heads = nn.ModuleList([SingleHeadAttention(layer_idx, i) for i in range(n_head)])
        self.out_proj = nn.Linear(n_head * d_k, d_model)
        
    def forward(self, x, kv_cache=None, use_cache=False):
        head_outputs = [head(x, kv_cache=kv_cache, use_cache=use_cache) for head in self.heads]
        out = torch.cat(head_outputs, dim=-1)
        out = self.out_proj(out)
        return out

    
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * d_model, d_model)
    
    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))
    

class Block(nn.Module):
    def __init__(self, layer_idx):
        super().__init__()
        self.att = MultiHeadAttention(layer_idx)
        self.ffn = FeedForward()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
    def forward(self, x, kv_cache=None, use_cache=False):
        x = x + self.att(self.ln1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + self.ffn(self.ln2(x))
        return x

class TransformerDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embed_proj = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(context_len, d_model)
        self.blocks = nn.ModuleList([Block(i) for i in range(n_layer)])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed_proj.weight

    def forward(self, idx, targets=None, kv_cache=None, use_cache=False):
        B, T = idx.shape

        if T > context_len:
            raise ValueError(f"Sequence length {T} exceeds context length {context_len}")

        past_len = 0
        if use_cache and kv_cache is not None and len(kv_cache) > 0:
            first_key = next(iter(kv_cache))
            past_len = kv_cache[first_key][0].shape[1]

        if past_len + T > context_len:
            raise ValueError(f"Total length {past_len + T} exceeds context length {context_len}")

        tok = self.token_embed_proj(idx)
        pos_ids = torch.arange(past_len, past_len + T, device=idx.device).view(1, T)
        pos = self.pos_embed(pos_ids)

        x = tok + pos

        for block in self.blocks:
            x = block(x, kv_cache=kv_cache, use_cache=use_cache)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss


@torch.no_grad()
def generate(model, idx, max_new_tokens):
    kv_cache = {}

    for step in range(max_new_tokens):
        if step == 0:
            logits, _ = model(idx, kv_cache=kv_cache, use_cache=True)
        else:
            logits, _ = model(idx[:, -1:], kv_cache=kv_cache, use_cache=True)

        next_token_logits = logits[:, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)

    return idx