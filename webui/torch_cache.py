"""PyTorch SDPA cache used by the Metal and native Windows CUDA workers."""
import torch
from torch.nn.functional import scaled_dot_product_attention


class TorchKVCache:
    """Keep the prefix and sliding patch window, plus every committed special token."""

    def __init__(self, *, layers, scale, window, device, special=5, **kwargs):
        self.dtype = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
        self.scale = scale
        self.window = window
        self.special = special
        self.patches = []
        self.specials = [[] for _ in range(layers)]
        self.count = 0
        self.pending = {}

    def begin(self):
        self.pending.clear()

    def write(self, layer, k, v):
        self.pending[layer] = torch.stack((k, v))

    def run(self, layer, q):
        current = self.pending[layer]
        visible = [frame[layer] for index, frame in self.patches
                   if index < self.scale or index >= self.count + 1 - self.window]
        k, v = torch.cat([*visible, current[:, self.special:],
                          *self.specials[layer], current[:, :self.special]], dim=1)
        out = scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
                                           k.transpose(0, 1).unsqueeze(0),
                                           v.transpose(0, 1).unsqueeze(0))
        return out.squeeze(0).transpose(0, 1).contiguous()

    def commit(self):
        patches = {}
        for layer, kv in self.pending.items():
            patches[layer] = kv[:, self.special:].contiguous()
            self.specials[layer].append(kv[:, :self.special].contiguous())
        self.patches.append((self.count, patches))
        if len(self.patches) > self.scale + self.window:
            self.patches.pop(self.scale)
        self.count += 1
        self.pending.clear()

    def rollback(self):
        self.pending.clear()
