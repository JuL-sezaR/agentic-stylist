"""Verify that PyTorch sees the NVIDIA GPU, report VRAM, and run a CUDA tensor op.

    uv run python scripts/check_gpu.py
"""

import sys
import time

import torch

GIB = 1024**3


def main() -> int:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Check your PyTorch CUDA build and NVIDIA driver.", file=sys.stderr)
        return 1

    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    major, minor = torch.cuda.get_device_capability(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)

    print(f"GPU: {name} (compute capability {major}.{minor})")
    print(f"VRAM: {free_bytes / GIB:.2f} GiB free / {total_bytes / GIB:.2f} GiB total")

    size = 2048
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    a = torch.randn((size, size), dtype=torch.float32, device=device)
    b = torch.randn((size, size), dtype=torch.float32, device=device)
    c = a @ b
    torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000

    checksum = float(c.mean().item())
    if not torch.isfinite(c).all():
        print("ERROR: GPU tensor operation produced non-finite values.", file=sys.stderr)
        return 1

    print(f"GPU matmul ({size}x{size} float32): OK in {elapsed_ms:.1f} ms (mean={checksum:.6f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
