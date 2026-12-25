"""PSNR, SSIM, delta-E00 and LPIPS between two uint8 sRGB images (HxWx3).

PSNR and SSIM: higher is better. Delta-E00 and LPIPS: lower is better.
"""

import functools

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _check(reference: np.ndarray, result: np.ndarray) -> None:
    for image in (reference, result):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected a uint8 HxWx3 image, got {image.dtype} {image.shape}")
    if reference.shape != result.shape:
        raise ValueError(f"image shapes differ: {reference.shape} and {result.shape}")


def psnr(reference: np.ndarray, result: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB; infinite for identical images."""
    _check(reference, result)
    if np.array_equal(reference, result):
        return float("inf")
    return float(peak_signal_noise_ratio(reference, result, data_range=255))


def ssim(reference: np.ndarray, result: np.ndarray) -> float:
    """Mean SSIM over the three channels, with the window of Wang et al. 2004 (Gaussian, 1.5)."""
    _check(reference, result)
    return float(
        structural_similarity(
            reference,
            result,
            channel_axis=2,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def delta_e00(reference: np.ndarray, result: np.ndarray) -> float:
    """CIEDE2000 colour difference, averaged over pixels."""
    _check(reference, result)
    return float(deltaE_ciede2000(rgb2lab(reference), rgb2lab(result)).mean())


@functools.cache
def _lpips_model() -> tuple:  # (module, device name)
    """LPIPS (AlexNet), loaded once. The first ever use downloads torchvision's weights."""
    import torch
    from lpips import LPIPS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return LPIPS(net="alex", verbose=False).to(device).eval(), device


def lpips(reference: np.ndarray, result: np.ndarray) -> float:
    """Learned perceptual distance; images at least 64 px on each side."""
    _check(reference, result)
    import torch

    model, device = _lpips_model()

    def tensor(image: np.ndarray) -> torch.Tensor:
        pixels = torch.tensor(np.ascontiguousarray(image), device=device)
        return pixels.permute(2, 0, 1)[None].float() / 127.5 - 1  # to [-1, 1]

    with torch.inference_mode():
        return float(model(tensor(reference), tensor(result)).item())
