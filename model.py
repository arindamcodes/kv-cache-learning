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

device = None
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")

class SingleHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_k)
        self.key_proj = nn.Linear(d_model, d_k)
        self.value_proj = nn.Linear(d_model, d_k)
        
        
    def forward(self, x): # x shape: (B, T, C)
        # Compute queries, keys, and values
        B, T, C = x.shape
        Q = self.query_proj(x) # Shape: (B, T, d_k)
        K = self.key_proj(x) # Shape: (B, T, d_k)
        V = self.value_proj(x) # Shape: (B, T, d_k)
        
        # Self-attention scores
        raw_attention = Q @ K.transpose(1, 2) # Shape: (B, T, d_k) @ (B, d_k, T) -> (B, T, T)
        scaled_attention = raw_attention/ (d_k ** 0.5) # Scale by sqrt(d_k)
        
        # Causal mask to prevent attending to future tokens
        mask = torch.tril(torch.ones(T, T, device=x.device)).bool() # Lower triangular mask
        scaled_attention = scaled_attention.masked_fill(~mask, float('-inf'))
        # scaled_attention shape: (B, T, T)
        
        # Attention probabilities
        attention_probs = F.softmax(scaled_attention, dim=-1)
        # attention_probs shape: (B, T, T)
        # Output of self-attention
        z = attention_probs @ V # Shape: (B, T, T) @ (B, T, d_k) -> (B, T, d_k)
        return z
    
    
class MultiHeadAttention(nn.Module):
    """ Now we will concat the outputs of single heads and project back to d_model dimension """
    
    def __init__(self):
        super().__init__()
        # Create multiple single head attention modules
        multi_heads = []
        for _ in range(n_head):
            multi_heads.append(SingleHeadAttention())
        self.heads = nn.ModuleList(multi_heads) # Register the heads as submodules
        self.out_proj = nn.Linear(n_head * d_k, d_model) # Final output
        
    
    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1) # Concatenate outputs of all heads
        out = self.out_proj(out) # Project back to d_model dimension
        return out
    
    
# In transformer block, we have multi-head attention followed by a feedforward network
# Let's implement a simple feedforward network first
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model) # First linear layer
        self.gelu = nn.GELU() # Activation function
        self.fc2 = nn.Linear(4 * d_model, d_model) # Second linear
    
    def forward(self, x):
        x = self.fc1(x) # Shape: (B, T, 4 * d_model)
        x = self.gelu(x) # Shape: (B, T, 4 * d_model)
        x = self.fc2(x) # Shape: (B, T, d_model)
        return x
    
    
class Block(nn.Module):
    """Single transformer block with multi-head attention and feedforward network"""
    def __init__(self):
        super().__init__()
        self.att = MultiHeadAttention()
        self.ffn = FeedForward()
        self.ln1 = nn.LayerNorm(d_model) # Layer norm after attention
        self.ln2 = nn.LayerNorm(d_model) # Layer norm after feedforward 
        
    def forward(self, x):
        if not GPT2:
            # post layer norm
            # Multi-head attention with residual connection and layer norm
            x = self.ln1(x + self.att(x)) # Shape: (B, T, d_model)
            # Feedforward network with residual connection and layer norm
            x = self.ln2(x + self.ffn(x)) # Shape: (B, T, d_model)
        else:
            # pre layer norm
            x = x + self.att(self.ln1(x)) # Shape: (B, T, d_model)      
            x = x + self.ffn(self.ln2(x)) # Shape: (B, T, d_model)  
        return x


class TransformerDecoder(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.token_embed_proj = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(context_len, embed_dim)
        self.blocks = nn.ModuleList([Block() for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False) # Final linear layer to project to vocab size
        if GPT2:
            # weight tying
            self.lm_head.weight = self.token_embed_proj.weight # Tie weights of token embedding and lm head 
        
        
    def forward(self, idx, targets=None):
        B, T = idx.shape
        # Get token embeddings
        if T > context_len:
            raise ValueError(f"Sequence length {T} exceeds model's context length {context_len}")
        token_embeddings = self.token_embed_proj(idx) # Shape: (T, C, d_model)
        # Get positional embeddings
        pos = self.pos_embed(torch.arange(T, device=idx.device).view(1, T)) # Shape: (1, T, d_model)
        # Add token and positional embeddings
        x = token_embeddings + pos # Shape: (B, T, d_model)
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x) #Shape: (B, T, d_model)
        # Final layer norm
        x = self.ln_final(x) # Shape: (B, T, d_model)
        # Project to vocab size
        logits = self.lm_head(x) # Shape: (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # Shape: (B*T, vocab_size)
            targets = targets.view(B*T) # Shape: (B*T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss
    
    
    def generate(self, idx, max_new_tokens):
        # idx shape: (B, T)
        B, T = idx.shape
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_len:] # Get the last context_len tokens
            logits, _ = self(idx_cond) # Get logits for the current context
            logits = logits[:, -1, :] # Get logits for the last token (B, vocab_size)
            probs = F.softmax(logits, dim=-1) # Convert logits to probabilities (B, vocab_size)
            next_token = torch.multinomial(probs, num_samples=1) # Sample the next token (B, 1)
            idx = torch.cat((idx, next_token), dim=1) # Append the new token to the sequence (B, T+1)
        return idx

if test_run == True:
    model = TransformerDecoder().to(device)
    
    idx = torch.randint(0, vocab_size, (B, context_len), device=device) # Random input indices
    targets = torch.randint(0, vocab_size, (B, context_len), device=device) # Random target indices
    
    logits, loss = model(idx, targets)
    print(f"Logits shape: {logits.shape}, Loss: {loss.item()}")
    
    # Test generation
    generated_idx = model.generate(idx, max_new_tokens=5)
    print(f"Generated indices: {generated_idx}")