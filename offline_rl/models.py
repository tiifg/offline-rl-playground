"""A from-scratch causal Transformer and a feed-forward imitation baseline."""

import math

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from .env import HORIZON, MOVES, OBS_DIM


class CausalAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.depth = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, valid, *, fast=False):
        batch, length, width = tokens.shape
        q, k, v = self.qkv(tokens).view(batch, length, 3, self.heads, self.depth).permute(2, 0, 3, 1, 4)
        if fast:
            # Valid tokens are a prefix, so causal attention already excludes trailing pads.
            mixed = scaled_dot_product_attention(q, k, v, is_causal=True,
                dropout_p=self.dropout.p if self.training else 0.0)
            return self.output(mixed.transpose(1, 2).reshape(batch, length, width)), None
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.depth)
        causal = torch.ones((length, length), dtype=torch.bool, device=tokens.device).tril()
        allowed = causal & valid[:, None, None, :] & valid[:, None, :, None]
        weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights.masked_fill(~allowed, 0)
        mixed = (self.dropout(weights) @ v).transpose(1, 2).reshape(batch, length, width)
        return self.output(mixed), weights


class Block(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.norm_ff = nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                nn.Linear(4 * width, width), nn.Dropout(dropout))

    def forward(self, tokens, valid, *, fast=False):
        updates, weights = self.attention(self.norm_attention(tokens), valid, fast=fast)
        tokens = tokens + self.dropout(updates)
        tokens = tokens + self.ff(self.norm_ff(tokens))
        return tokens.masked_fill(~valid.unsqueeze(-1), 0), weights


class DecisionTransformer(nn.Module):
    def __init__(self, width=48, heads=3, layers=2, dropout=0.1, use_rtg=True):
        super().__init__()
        self.state = nn.Linear(OBS_DIM, width)
        self.action = nn.Embedding(len(MOVES), width)
        self.rtg = nn.Linear(1, width) if use_rtg else None
        self.time = nn.Embedding(HORIZON, width)
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(MOVES)))
        self.token_names = ("R", "S", "A") if use_rtg else ("S", "A")

    def forward(self, observations, actions, rtg, timesteps, mask, *, attention=False, right_padded=False):
        batch, length = actions.shape
        modalities = [self.state(observations), self.action(actions)]
        if self.rtg is not None:
            modalities.insert(0, self.rtg(rtg.unsqueeze(-1)))
        tokens = torch.stack(modalities, dim=2) + self.time(timesteps).unsqueeze(2)
        stride = len(modalities)
        valid = mask.repeat_interleave(stride, dim=1)
        tokens = self.input_norm(tokens.flatten(1, 2)).masked_fill(~valid.unsqueeze(-1), 0)
        weights_by_layer = []
        for block in self.blocks:
            tokens, weights = block(tokens, valid, fast=right_padded and not attention)
            if attention:
                weights_by_layer.append(weights)
        state_index = self.token_names.index("S")
        logits = self.output(tokens.reshape(batch, length, stride, -1)[:, :, state_index])
        return logits, weights_by_layer


class BehaviorCloning(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(OBS_DIM, width), nn.ReLU(),
                                     nn.Linear(width, width), nn.ReLU(),
                                     nn.Linear(width, len(MOVES)))

    def forward(self, observations, actions, rtg, timesteps, mask, *, attention=False, right_padded=False):
        return self.network(observations), []
