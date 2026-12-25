"""Print the GPU name and VRAM and run one tensor operation on it.

    uv run python scripts/check_gpu.py
"""

import sys

import torch


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit(
            f"No CUDA GPU found (torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Check the NVIDIA driver (nvidia-smi) and that `uv sync` installed the CUDA build."
        )
    free, total = torch.cuda.mem_get_info()  # before our own tensors, so "free" is what we found
    print(f"GPU:  {torch.cuda.get_device_name()}")
    print(f"VRAM: {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")

    ones = torch.ones((512, 512), device="cuda")
    result = (ones @ ones).sum().item()
    if result != 512**3:
        sys.exit(f"Tensor test failed: expected {512**3}, got {result}")
    print(f"Tensor test on {ones.device}: 512x512 matrix product is correct")


if __name__ == "__main__":
    main()
