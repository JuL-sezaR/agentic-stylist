"""Repeat a low-resolution edit on the full-resolution photo without upscaling it.

Global colour edits can be transferred with a 3D RGB LUT (`method="lut"`), while spatially varying
edits (such as `region_match`) can be transferred with Bilateral Guided Upsampling
(`method="bilateral"`, Chen et al. 2016) so every original texture stays intact. A local edit has
new content: only its region is upsampled and pasted in.
"""

from typing import Literal

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import spsolve

from tools.edit import composite
from tools.profile import check_image

LONG_SIDE = 512  # the size the loops work on
SIZE = 17  # LUT nodes per channel
SMOOTH = 0.1  # weight of neighbouring nodes agreeing; it also fills nodes no pixel reaches
ROWS = 256  # of the full image interpolated at a time
GRID_SHAPE = (16, 16, 8)  # bilateral grid: (spatial y, spatial x, luma)
GRID_SMOOTH_SPATIAL = 0.5
GRID_SMOOTH_LUMA = 0.5
GRID_REG = 1e-4  # keeps empty/flat grids well-conditioned and defaults unseen cells to identity
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def downscale(image: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1:
        return image.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _trilinear_weights(coords: np.ndarray, shape: tuple[int, int, int]) -> sparse.csr_matrix:
    """N x prod(shape) trilinear interpolation matrix for 3-D coordinates inside `shape`."""
    limits = np.array(shape, dtype=int) - 2
    low = np.clip(np.floor(coords).astype(int), 0, limits)
    part = coords - low
    n = len(coords)
    rows, columns, weights = [], [], []
    for corner in np.ndindex(2, 2, 2):
        node = low + corner
        rows.append(np.arange(n))
        columns.append(np.ravel_multi_index(node.T, shape))
        weights.append(np.prod(np.where(corner, part, 1 - part), axis=1))
    return sparse.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n, int(np.prod(shape))),
    )


def fit_lut(source: np.ndarray, result: np.ndarray, size: int = SIZE) -> np.ndarray:
    """size^3 x 3 residuals: least squares through trilinear weights, with a smoothness term."""
    check_image(source)
    check_image(result)
    if source.shape != result.shape:
        raise ValueError("fit_lut needs a photo and its result of one size")
    at = source.reshape(-1, 3).astype(np.float64) / 255 * (size - 1)
    weigh = _trilinear_weights(at, (size, size, size))
    step = sparse.diags_array([-1.0, 1.0], offsets=[0, 1], shape=(size - 1, size))
    one = sparse.identity(size)
    steps = sparse.vstack(
        [
            sparse.kron(sparse.kron(step, one), one),
            sparse.kron(sparse.kron(one, step), one),
            sparse.kron(sparse.kron(one, one), step),
        ]
    )
    system = (weigh.T @ weigh + SMOOTH * steps.T @ steps).tocsc()
    wanted = weigh.T @ (result.reshape(-1, 3).astype(np.float64) - source.reshape(-1, 3))
    return spsolve(system, wanted).reshape(size, size, size, 3).astype(np.float32)


def apply_lut(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    check_image(image)
    out = np.empty_like(image)
    for top in range(0, image.shape[0], ROWS):
        strip = image[top : top + ROWS].astype(np.float32)
        at = np.moveaxis(strip / 255 * (len(lut) - 1), 2, 0)
        added = np.stack(
            [map_coordinates(lut[..., c], at, order=1, mode="nearest") for c in range(3)], axis=2
        )
        out[top : top + ROWS] = np.rint(np.clip(strip + added, 0, 255))
    return out


def fit_bilateral_grid(
    source: np.ndarray,
    result: np.ndarray,
    grid_shape: tuple[int, int, int] = GRID_SHAPE,
    *,
    smooth_spatial: float = GRID_SMOOTH_SPATIAL,
    smooth_luma: float = GRID_SMOOTH_LUMA,
    reg: float = GRID_REG,
) -> np.ndarray:
    """Fit a (gh, gw, gd, 3, 4) residual affine bilateral grid from `source` to `result`."""
    check_image(source)
    check_image(result)
    if source.shape != result.shape:
        raise ValueError("fit_bilateral_grid needs a photo and its result of one size")
    gh, gw, gd = grid_shape
    if min(gh, gw, gd) < 2:
        raise ValueError(f"grid_shape entries must be >= 2, got {grid_shape}")

    height, width = source.shape[:2]
    src = source.astype(np.float64) / 255.0
    dst = result.astype(np.float64) / 255.0
    luma = src @ LUMA.astype(np.float64)

    ys = np.linspace(0.0, gh - 1.0, height) if height > 1 else np.zeros(1)
    xs = np.linspace(0.0, gw - 1.0, width) if width > 1 else np.zeros(1)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    coords = np.stack([yy.ravel(), xx.ravel(), (luma * (gd - 1.0)).ravel()], axis=1)

    slice_mat = _trilinear_weights(coords, grid_shape)
    rgb = src.reshape(-1, 3)
    features = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1)
    design = sparse.hstack(
        [slice_mat.multiply(features[:, k : k + 1]) for k in range(4)], format="csr"
    )

    dy = sparse.diags_array([-1.0, 1.0], offsets=[0, 1], shape=(gh - 1, gh))
    dx = sparse.diags_array([-1.0, 1.0], offsets=[0, 1], shape=(gw - 1, gw))
    dz = sparse.diags_array([-1.0, 1.0], offsets=[0, 1], shape=(gd - 1, gd))
    iy, ix, iz = sparse.identity(gh), sparse.identity(gw), sparse.identity(gd)
    ly = sparse.kron(sparse.kron(dy, ix), iz)
    lx = sparse.kron(sparse.kron(iy, dx), iz)
    lz = sparse.kron(sparse.kron(iy, ix), dz)
    cells = gh * gw * gd
    reg_cell = (
        smooth_spatial * (ly.T @ ly + lx.T @ lx)
        + smooth_luma * (lz.T @ lz)
        + reg * sparse.identity(cells)
    )
    reg_all = sparse.block_diag([reg_cell] * 4, format="csc")

    system = (design.T @ design).tocsc() + reg_all
    rhs = design.T @ (dst.reshape(-1, 3) - rgb)
    coeffs = spsolve(system, rhs)
    return coeffs.reshape(4, gh, gw, gd, 3).transpose(1, 2, 3, 4, 0).astype(np.float32)


def apply_bilateral_grid(image: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Apply a (gh, gw, gd, 3, 4) residual affine bilateral grid to `image` in strips."""
    check_image(image)
    if grid.ndim != 5 or grid.shape[3:] != (3, 4):
        raise ValueError(f"expected bilateral grid of shape (gh, gw, gd, 3, 4), got {grid.shape}")
    height, width = image.shape[:2]
    gh, gw, gd = grid.shape[:3]
    xs = (np.arange(width, dtype=np.float32) / max(1, width - 1)) * (gw - 1)
    out = np.empty_like(image)
    for top in range(0, height, ROWS):
        strip = image[top : top + ROWS].astype(np.float32) / 255.0
        ys = (np.arange(top, top + strip.shape[0], dtype=np.float32) / max(1, height - 1)) * (
            gh - 1
        )
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        zz = (strip @ LUMA) * (gd - 1)
        at = np.stack([yy, xx, zz], axis=0)
        delta = np.empty_like(strip)
        r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
        for c in range(3):
            a0 = map_coordinates(grid[..., c, 0], at, order=1, mode="nearest")
            a1 = map_coordinates(grid[..., c, 1], at, order=1, mode="nearest")
            a2 = map_coordinates(grid[..., c, 2], at, order=1, mode="nearest")
            a3 = map_coordinates(grid[..., c, 3], at, order=1, mode="nearest")
            delta[..., c] = a0 * r + a1 * g + a2 * b + a3
        out[top : top + ROWS] = np.rint(np.clip((strip + delta) * 255.0, 0.0, 255.0))
    return out


def transfer(
    full: np.ndarray,
    small: np.ndarray,
    small_result: np.ndarray,
    *,
    method: Literal["lut", "bilateral"] = "lut",
) -> np.ndarray:
    """Repeat the edit that turned `small` into `small_result` on `full`."""
    if method not in ("lut", "bilateral"):
        raise ValueError(f"unknown fullres transfer method: {method!r}")
    if full.shape == small.shape:
        return small_result.copy()
    if method == "bilateral":
        return apply_bilateral_grid(full, fit_bilateral_grid(small, small_result))
    return apply_lut(full, fit_lut(small, small_result))


def _upsample_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a boolean mask to (width, height) smoothly without staircase artefacts."""
    resized = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    return resized >= 0.5


def transfer_local(
    full: np.ndarray,
    small: np.ndarray,
    small_result: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Paste the changed region of `small_result`, upsampled, into `full`; the rest of `full`
    stays byte-identical. If `mask` (HxW bool, at `small` or `full` size) is given, use it."""
    check_image(full)
    check_image(small)
    check_image(small_result)
    if mask is not None and (
        mask.dtype != bool or mask.shape not in (small.shape[:2], full.shape[:2])
    ):
        raise ValueError("mask must be a bool array matching small or full image size")

    if full.shape == small.shape:
        if mask is None:
            return small_result.copy()
        return full.copy() if not mask.any() else composite(full, small_result, mask)

    size = (full.shape[1], full.shape[0])
    if mask is None:
        changed = (small != small_result).any(axis=2)
        if not changed.any():
            return full.copy()
        closed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))
        full_mask = _upsample_mask(closed.astype(bool), size)
    elif mask.shape == small.shape[:2]:
        if not mask.any():
            return full.copy()
        full_mask = _upsample_mask(mask, size)
    else:
        if not mask.any():
            return full.copy()
        full_mask = mask

    if not full_mask.any():
        return full.copy()
    return composite(full, cv2.resize(small_result, size, interpolation=cv2.INTER_CUBIC), full_mask)


def high_frequency_kept(original: np.ndarray, result: np.ndarray, edited: np.ndarray) -> dict:
    """How the fine detail of `result` compares with the original's outside `edited` (HxW bool):
    correlation (same texture in the same place) and energy ratio (as much of it)."""
    check_image(original)
    check_image(result)
    if original.shape != result.shape:
        raise ValueError("high_frequency_kept needs original and result of one size")
    if edited.dtype != bool or edited.shape != original.shape[:2]:
        raise ValueError("edited must be a bool mask of the image's size")
    if int((~edited).sum()) < 2:
        raise ValueError("high_frequency_kept needs at least two unedited pixels")

    details = []
    for image in (original, result):
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        details.append((grey - cv2.GaussianBlur(grey, (0, 0), 2))[~edited])
    before, after = details
    std_before, std_after = float(before.std()), float(after.std())
    eps = 1e-6
    if std_before < eps and std_after < eps:
        return {"correlation": 1.0, "energy_ratio": 1.0}
    if std_before < eps:
        return {"correlation": 0.0, "energy_ratio": float("inf")}
    if std_after < eps:
        return {"correlation": 0.0, "energy_ratio": 0.0}
    return {
        "correlation": float(np.corrcoef(before, after)[0, 1]),
        "energy_ratio": float(std_after / std_before),
    }
