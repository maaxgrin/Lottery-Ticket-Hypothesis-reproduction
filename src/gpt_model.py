import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Single-head causal self-attention used by the character GPT."""

    def __init__(self, n_embd, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, block_size, block_size),
        )

    def forward(self, x):
        _, time_steps, channels = x.size()

        key = self.key(x)
        query = self.query(x)
        value = self.value(x)

        scores = query @ key.transpose(-2, -1)
        scores = scores / math.sqrt(channels)
        scores = scores.masked_fill(self.causal_mask[:, :time_steps, :time_steps] == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        return weights @ value


class TransformerBlock(nn.Module):
    """Minimal transformer block matching the course mini-GPT structure."""

    def __init__(self, n_embd, block_size):
        super().__init__()
        self.attention = CausalSelfAttention(n_embd, block_size)
        self.norm_1 = nn.LayerNorm(n_embd)
        self.feed_forward = nn.Linear(n_embd, n_embd)
        self.norm_2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = self.norm_1(x + self.attention(x))
        x = self.norm_2(x + F.relu(self.feed_forward(x)))
        return x


class CharacterGPT(nn.Module):
    """Character-level GPT for next-character prediction."""

    def __init__(self, block_size, n_embd, n_layer, vocab_size):
        super().__init__()
        self.block_size = block_size
        self.config = {
            "block_size": block_size,
            "n_embd": n_embd,
            "n_layer": n_layer,
            "vocab_size": vocab_size,
        }

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, block_size) for _ in range(n_layer)]
        )
        self.norm = nn.LayerNorm(n_embd)
        self.output = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, input_ids):
        _, time_steps = input_ids.size()
        if time_steps > self.block_size:
            raise ValueError(f"Sequence length {time_steps} exceeds block size {self.block_size}.")

        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.output(x)

    def get_loss(self, input_ids, targets):
        logits = self(input_ids)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def build_character_gpt(config):
    return CharacterGPT(
        block_size=config["block_size"],
        n_embd=config["n_embd"],
        n_layer=config["n_layer"],
        vocab_size=config["vocab_size"],
    )
