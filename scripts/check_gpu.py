"""Check the deep-learning install: PyTorch sees the NVIDIA GPU and PyTorch Geometric runs a tiny graph on it.

    uv run --extra deep --extra aml python scripts/check_gpu.py
"""

from __future__ import annotations

import torch


def main() -> None:
    print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("-> the GPU is not visible: torch was probably installed from PyPI (CPU-only on Windows).")
        return
    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GB")
    import torch_geometric
    from torch_geometric.nn import SAGEConv

    x = torch.randn(5, 4, device=dev)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], device=dev)
    out = SAGEConv(4, 8).to(dev)(x, edge_index)
    print(f"torch_geometric {torch_geometric.__version__}: SAGEConv on GPU -> output {tuple(out.shape)}  OK")


if __name__ == "__main__":
    main()
