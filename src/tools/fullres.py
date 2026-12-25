"""Repeat a low-resolution edit on the full-resolution photo without upscaling it.

A global colour edit is fitted as a 3D LUT (what it adds to each RGB value) from the small photo to
the small result and applied to the full photo, so every original texture stays. A local edit has
new content: only its region is upsampled and pasted in.

shortcut: the LUT cannot repeat an edit that differs between places with the same colour
(region_match); use a bilateral grid if the agent starts choosing such tools.
"""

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


def downscale(image: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    height, width = image.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1:
        return image.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def fit_lut(source: np.ndarray, result: np.ndarray, size: int = SIZE) -> np.ndarray:
    """size^3 x 3 residuals: least squares through trilinear weights, with a smoothness term."""
    check_image(source)
    if source.shape != result.shape:
        raise ValueError("fit_lut needs a photo and its result of one size")
    at = source.reshape(-1, 3).astype(np.float64) / 255 * (size - 1)
    low = np.minimum(at.astype(int), size - 2)
    part = at - low
    rows, columns, weights = [], [], []
    for corner in np.ndindex(2, 2, 2):
        node = low + corner
        rows.append(np.arange(len(at)))
        columns.append(np.ravel_multi_index(node.T, (size,) * 3))
        weights.append(np.prod(np.where(corner, part, 1 - part), axis=1))
    weigh = sparse.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
        shape=(len(at), size**3),
    )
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


def transfer(full: np.ndarray, small: np.ndarray, small_result: np.ndarray) -> np.ndarray:
    """The global edit that turned `small` into `small_result`, applied to `full`."""
    if full.shape == small.shape:
        return small_result.copy()
    return apply_lut(full, fit_lut(small, small_result))


def transfer_local(full: np.ndarray, small: np.ndarray, small_result: np.ndarray) -> np.ndarray:
    """Paste the changed region of `small_result`, upsampled, into `full`; the rest of `full`
    stays byte-identical."""
    if full.shape == small.shape:
        return small_result.copy()
    changed = (small != small_result).any(axis=2)
    if not changed.any():
        return full.copy()
    size = (full.shape[1], full.shape[0])
    closed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))
    mask = cv2.resize(closed, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    return composite(full, cv2.resize(small_result, size, interpolation=cv2.INTER_CUBIC), mask)


def high_frequency_kept(original: np.ndarray, result: np.ndarray, edited: np.ndarray) -> dict:
    """How the fine detail of `result` compares with the original's outside `edited` (HxW bool):
    correlation (same texture in the same place) and energy ratio (as much of it)."""
    details = []
    for image in (original, result):
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        details.append((grey - cv2.GaussianBlur(grey, (0, 0), 2))[~edited])
    before, after = details
    return {
        "correlation": float(np.corrcoef(before, after)[0, 1]),
        "energy_ratio": float(after.std() / before.std()),
    }
