"""Small decoder: pre-RMSNorm, RoPE, SwiGLU, tied embeddings and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    activation: str = "silu"
    output_weights: str = "tied"  # "tied" shares the embedding matrix, "separate" adds self.head

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1:
            raise ValueError("All model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"):
            raise ValueError("Supported activations: silu, gelu")
        if self.output_weights not in ("tied", "separate"):
            raise ValueError("Supported output weights: tied, separate")


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 1: causal attention. x is [B, T, C]; return [B, T, C].

        Project Q/K/V, split C into heads, apply rotate to Q and K,
        calculate scaled attention scores, mask future positions, normalize
        with softmax, combine values, merge heads and apply self.out.
        cos/sin contain positions up to the configured maximum context.
        See assignment.md for exact shapes, scaling and mask direction.
        """
        batch_size, time_steps, width = x.shape
        head_count = self.heads
        head_size = width // head_count  # D = C / H

        # Step 1: one projection produces Q, K and V side by side, then split it.
        # qkv: [B, T, C] -> [B, T, 3C]; each of the three is [B, T, C].
        query, key, value = self.qkv(x).split(width, dim=-1)

        # Step 2: cut the width into heads: [B, T, C] -> [B, H, T, D].
        # view() groups the C columns as H blocks of D; transpose(1, 2) puts the
        # head axis in front so every head has its own [T, D] table.
        def split_into_heads(tensor):
            return tensor.view(batch_size, time_steps, head_count, head_size).transpose(1, 2)

        query = split_into_heads(query)  # [B, H, T, D]
        key = split_into_heads(key)      # [B, H, T, D]
        value = split_into_heads(value)  # [B, H, T, D]

        # Step 3: rotate queries and keys by the position of their token (RoPE).
        # cos/sin are [context, D/2] and hold one angle pair per position, so the
        # first time_steps rows are the rows for our window. rotate() turns the
        # adjacent pairs along the last axis, i.e. it wants [..., D/2] and gets
        # it by broadcasting [T, D/2] over batch and head. Values stay untouched.
        position_cos = cos[:time_steps]  # [T, D/2]
        position_sin = sin[:time_steps]  # [T, D/2]
        query = rotate(query, position_cos, position_sin)  # [B, H, T, D]
        key = rotate(key, position_cos, position_sin)      # [B, H, T, D]

        # Step 4: score every query against every key, scaled by 1/sqrt(D).
        # [B, H, T, D] @ [B, H, D, T] -> [B, H, T, T]
        scores = query @ key.transpose(-2, -1) / math.sqrt(head_size)

        # Step 5: forbid looking ahead. triu(..., diagonal=1) marks every cell
        # above the diagonal, i.e. pairs where the key sits *after* the query.
        # -inf before the softmax becomes exactly 0 afterwards, so a row is a
        # probability distribution over the past only. Row i always keeps its
        # diagonal cell (j == i), so no row is ever fully masked.
        not_written_yet = torch.triu(
            torch.ones(time_steps, time_steps, dtype=torch.bool, device=x.device),
            diagonal=1,
        )  # [T, T]
        scores = scores.masked_fill(not_written_yet, float("-inf"))

        # Step 6: turn each row of scores into weights that sum to one. Softmax
        # runs in float32 because exp() of a large score would overflow in bf16;
        # the result is cast back so the next multiplication matches the values.
        attention_weights = F.softmax(scores.float(), dim=-1).to(value.dtype)  # [B, H, T, T]

        # Step 7: every position takes the weighted average of the values that
        # its row points at. The head axis is a batch axis for '@', so heads
        # never mix here.
        mixed_values = attention_weights @ value  # [B, H, T, D]

        # Step 8: undo the head split: [B, H, T, D] -> [B, T, H, D] -> [B, T, C].
        # reshape (not view) is required because transpose left the tensor
        # non-contiguous. self.out then mixes the heads with the learned W_O.
        merged = mixed_values.transpose(1, 2).reshape(batch_size, time_steps, width)
        return self.out(merged)  # [B, T, C]


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = 64 * math.ceil((8 * config.width / 3) / 64)
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 2: connect the supplied layers into a transformer block.

        Normalize before each sublayer. Keep both residual connections.
        Use self.activation to select silu (baseline) or gelu (easy variant).
        See assignment.md for the gated feed-forward equation.
        """
        # Sublayer 1: tokens talk to each other. Normalize a copy for the
        # attention, keep x itself untouched and add the update to it.
        x = x + self.attn(self.attn_norm(x), cos, sin)  # [B, T, C]

        # Sublayer 2: every token thinks on its own. The norm sees the stream
        # *after* the first addition, which is why it happens here and not above.
        h = self.ffn_norm(x)  # [B, T, C]
        activation = F.silu if self.activation == "silu" else F.gelu
        # gate decides how much passes, up decides what passes; down narrows
        # the widened hidden layer back to the model width.
        gated = activation(self.gate(h)) * self.up(h)  # [B, T, hidden], elementwise
        x = x + self.down(gated)  # [B, T, C]
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.width // config.heads
        angles = torch.outer(torch.arange(config.context).float(),
                             10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))
        # "separate": a second matrix for the output (unembedding) instead of
        # reusing the embedding matrix. It is built *after* the loops above,
        # because nn.Linear() draws random numbers in its own constructor: built
        # earlier it would shift the whole init stream and the shared trunk would
        # start with different weights than in the tied model. Initialised with
        # the same std as every other projection, as the assignment asks.
        self.head = None
        if config.output_weights == "separate":
            self.head = nn.Linear(config.width, config.vocab_size, bias=False)
            nn.init.normal_(self.head.weight, std=0.02)

    def forward(self, ids, targets=None):
        """TODO 3: token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        Use the blocks, final RMSNorm and tied embedding/output weights.
        The caller already shifts the targets; do not shift them again.
        """
        if ids.ndim != 2:
            raise ValueError(f"ids must be two-dimensional [batch, time], got {tuple(ids.shape)}")
        batch_size, time_steps = ids.shape
        if not 1 <= time_steps <= self.config.context:
            raise ValueError(f"sequence length must be 1..{self.config.context}, got {time_steps}")

        # Lookup: token id -> its own row of C learned numbers. [B, T] -> [B, T, C]
        x = self.embedding(ids)

        # The residual stream passes through every block; each block only adds
        # to it. cos/sin are the shared RoPE tables for all positions.
        for block in self.blocks:
            x = block(x, self.cos, self.sin)

        # Final norm: without it the logits scale with the stream's length.
        x = self.norm(x)

        # Unembedding: [B, T, C] -> [B, T, vocab] scores for the next token.
        # Tied reuses the embedding matrix (same matmul, no extra parameters);
        # separate uses its own learned projection.
        if self.head is None:
            logits = x @ self.embedding.weight.transpose(0, 1)
        else:
            logits = self.head(x)

        if targets is None:
            return logits, None

        # Mean cross-entropy over all counted positions, computed in float32.
        # -100 marks positions without a target (padding / evaluation boundary).
        loss = F.cross_entropy(
            logits.float().flatten(0, 1),  # [B*T, vocab]
            targets.flatten(),             # [B*T]
            ignore_index=-100,
        )
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context:])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
