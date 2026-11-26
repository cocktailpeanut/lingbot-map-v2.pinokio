"""Native Windows CUDA worker using PyTorch SDPA with the upstream BF16 model."""
from lingbot_map2 import load_model
from lingbot_map2.aggregator import stream
from lingbot_map2.utils import cli
from .torch_cache import TorchKVCache


def load_cuda(*args, **kwargs):
    model = load_model(*args, **kwargs)
    model.metadata["attention"] = "PyTorch SDPA on CUDA"
    return model


if __name__ == "__main__":
    stream.PagedKVCache = TorchKVCache
    cli.load_model = load_cuda
    cli.main()
