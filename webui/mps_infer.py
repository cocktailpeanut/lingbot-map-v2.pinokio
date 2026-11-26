"""Apple Silicon worker for the upstream streaming inference CLI."""

import torch

from lingbot_map2.aggregator import stream
from lingbot_map2.models.gcr_base import NativeModel
from lingbot_map2.models.gcr_stream import GCRStream
from lingbot_map2.utils import cli
from lingbot_map2.utils.checkpoint import resolve_checkpoint
from .torch_cache import TorchKVCache


def load_mps(checkpoint, *, config, device, depth, width, height, compile, max_frames):
    from dataclasses import replace

    if device != "mps" or compile or not torch.backends.mps.is_available():
        raise ValueError("This worker requires Apple Metal and eager inference.")
    path, spec, config_path = resolve_checkpoint(checkpoint, config)
    capacity = spec.max_frames if max_frames is None else max_frames
    native = NativeModel(spec.spatial_rope, max_frames=capacity)
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(data, dict) or data.get("training_mode", "causal") != "causal":
        raise ValueError("Expected a causal LingBot checkpoint")
    native.load_state_dict(data.get("model", data), strict=True)
    del data
    if not depth:
        native.depth_head = None
    # The upstream position tables use double precision. Generate those small
    # tables on CPU and transfer their complex64 phases to Metal.
    rope = native.aggregator.rope3d
    build_phases = rope.forward

    def metal_phases(*args, device, **kwargs):
        phases = build_phases(*args, device=torch.device("cpu"), **kwargs)
        return phases.to(torch.complex64).to(device)

    rope.forward = metal_phases
    native.eval().to(device)
    metadata = dict(release="LingBot-Map2 Streaming (causal-only)",
                    checkpoint_sha256=spec.sha256, checkpoint_config=spec.to_dict(),
                    checkpoint_config_path=str(config_path), depth_enabled=depth,
                    temporal_capacity=capacity, attention="PyTorch SDPA on MPS",
                    precision="FP32", compile=False)
    return GCRStream(native, replace(spec, max_frames=capacity), metadata,
                     width=width, height=height)


if __name__ == "__main__":
    # These two substitutions are local to this worker. Linux CUDA uses upstream infer.py.
    stream.PagedKVCache = TorchKVCache
    cli.load_model = load_mps
    cli.main()
