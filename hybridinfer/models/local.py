"""Small, randomly initialized decoder for scheduling and kernel experiments.

Full prefill is tiled in blocks of W queries attending at most two W-key
blocks. Decode uses one W-key block per row. Both paths implement exactly
the same local causal attention and relative (ALiBi) position bias.
"""
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class EngineConfig:
    device: str = "cpu"
    dtype: str = "auto"
    seed: int = 41
    vocab_size: int = 256
    dim: int = 32
    heads: int = 2
    layers: int = 2
    window: int = 32
    max_batch_size: int = 8
    max_seq_len: int = 1 << 20
    prefix_capacity: int = 8
    prefill_chunk: int = 1024
    checkpoint: str | None = None

    def __post_init__(self):
        for field in ("vocab_size", "dim", "heads", "layers", "window", "max_batch_size",
                      "max_seq_len", "prefix_capacity", "prefill_chunk"):
            n = getattr(self, field)
            if type(n) is not int or n < 1:
                raise ValueError(f"{field} must be a positive integer")
        if self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")
        if self.dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise ValueError("unsupported dtype")
        if self.vocab_size >= 2**31:
            raise ValueError("vocab_size must fit int32")

    def resolve(self):
        if self.device.split(":")[0] == "npu":
            import torch_npu  # noqa: F401 - registers the private-use device
            torch.npu.set_device(self.device)
        device = torch.device(self.device)
        dtype = self.dtype
        if dtype == "auto":
            dtype = "bfloat16" if device.type == "npu" else "float32"
        return device, getattr(torch, dtype)


def _rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-5)


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, init: Callable):
        super().__init__()
        self.qkv = init(3 * dim, dim)
        self.out = init(dim, dim)
        self.gate_up = init(4 * dim, dim)
        self.down = init(dim, 2 * dim)

    def project(self, hidden, heads):
        batch, length, dim = hidden.shape
        packed = F.linear(_rms(hidden), self.qkv)
        return packed.view(batch, length, 3, heads, dim // heads).permute(2, 0, 3, 1, 4).unbind(0)

    def finish(self, hidden, context):
        context = context.transpose(1, 2).reshape_as(hidden)
        hidden = hidden + F.linear(context, self.out)
        gate, up = F.linear(_rms(hidden), self.gate_up).chunk(2, dim=-1)
        return hidden + F.linear(F.silu(gate) * up, self.down)


class LocalDecoder(nn.Module):
    def __init__(self, cfg: EngineConfig):
        super().__init__()
        self.cfg = cfg
        rng = torch.Generator(device="cpu").manual_seed(cfg.seed)

        def init(out, width):
            tensor = torch.randn(out, width, generator=rng, device="cpu", dtype=torch.float32)
            return nn.Parameter(tensor * (width ** -0.5), requires_grad=False)

        self.embedding = init(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(DecoderLayer(cfg.dim, init) for _ in range(cfg.layers))
        self.lm_head = init(cfg.vocab_size, cfg.dim)
        self.scale = (cfg.dim // cfg.heads) ** -0.5
        w = cfg.window
        slopes = 2.0 ** (-torch.arange(1, cfg.heads + 1, dtype=torch.float32) * (8 / cfg.heads))
        age = torch.arange(w).view(w, 1) + w - torch.arange(2*w)
        bias = -slopes.view(cfg.heads, 1, 1) * age
        bias.masked_fill_((age < 0) | (age >= w), -torch.inf)
        self.register_buffer("tile_bias", bias[None, :, None], persistent=False)
        self.register_buffer("step_bias", bias[None, :, -1:, w:].clone(), persistent=False)
        self.register_buffer("offset", torch.arange(w, dtype=torch.long), persistent=False)
        if cfg.checkpoint:
            self.load_state_dict(torch.load(cfg.checkpoint, map_location="cpu", weights_only=True),
                                 strict=True)

    def predict(self, x):
        return F.linear(_rms(x[:, -1]), self.lm_head).argmax(-1)

    def prefill(self, ids, history, valid):
        """Consume one request chunk. History is [1, layers, 2, heads, W, head_dim]."""
        b, n = ids.shape
        if b != 1 or history.size(0) != 1 or valid.size(0) != 1:
            raise ValueError("prefill expects one sequence (B=1)")
        w, h = self.cfg.window, self.cfg.heads
        pad = -n % w
        x = F.embedding(F.pad(ids, (0, pad)), self.embedding)
        tiles = (n + pad) // w
        # Only the first key block can contain uninitialized history.
        prefix_padding = self.offset.unsqueeze(0) < (w - valid[:, None])
        invalid = F.pad(prefix_padding, (0, w), value=False)
        updated = []
        for layer, block in enumerate(self.blocks):
            q, k, v = block.project(x, h)
            all_k = torch.cat((history[:, layer, 0], k), dim=2)
            all_v = torch.cat((history[:, layer, 1], v), dim=2)
            updated.append(torch.stack((all_k[:, :, n:n+w], all_v[:, :, n:n+w]), dim=1))

            def pairs(y):
                # The previous and current tile are adjacent along time.
                return torch.cat((y[:, :, :-w].reshape(b, h, tiles, w, -1),
                                  y[:, :, w:].reshape(b, h, tiles, w, -1)), dim=3)

            logits = (q.reshape(b, h, tiles, w, -1) @ pairs(all_k).transpose(-1, -2))
            logits = logits * self.scale + self.tile_bias
            logits[:, :, 0].masked_fill_(invalid[:, None, None, :], -torch.inf)
            weights = torch.softmax(logits, dim=-1, dtype=torch.float32).to(x.dtype)
            attended = (weights @ pairs(all_v)).reshape(b, h, n+pad, -1)
            x = block.finish(x, attended)
        # Return only the last hidden state. Vocabulary projection waits for
        # the last chunk of the request.
        return x[:, n-1:n], torch.stack(updated, dim=1), (valid+n).clamp_max(w)

    def decode(self, ids, history, valid):
        """Shape-stable one-token path. No host reads or data-dependent loops."""
        x = F.embedding(ids[:, None], self.embedding)
        updated = []
        valid = (valid + 1).clamp_max(self.cfg.window)
        missing = self.offset[None, :] < (self.cfg.window - valid[:, None])
        bias = self.step_bias.masked_fill(missing[:, None, None, :], -torch.inf)
        for layer, block in enumerate(self.blocks):
            q, k, v = block.project(x, self.cfg.heads)
            key = torch.cat((history[:, layer, 0, :, 1:], k), dim=2)
            value = torch.cat((history[:, layer, 1, :, 1:], v), dim=2)
            updated.append(torch.stack((key, value), dim=1))
            logits = (q @ key.transpose(-1, -2)) * self.scale + bias
            weights = torch.softmax(logits, dim=-1, dtype=torch.float32).to(x.dtype)
            x = block.finish(x, weights @ value)
        return self.predict(x), torch.stack(updated, dim=1), valid
