"""Line a camera render up with a retouched version of the same photo, pixel to pixel.

The retouched image can be a crop, a turned or a rescaled copy of the render, with very different
tones. Keypoints give the transform; phase correlation checks the result.
"""

import cv2
import numpy as np

MATCH_EDGE = 1600  # long edge on which keypoints are found
CHECK_EDGE = 1024  # long edge on which the result is verified
MAX_SHIFT = 1.0  # pixels that may remain at CHECK_EDGE
MIN_MATCHES = 6  # keypoint pairs that must agree on one transform
EDGE_SLACK = 2.0  # pixels the expert frame may stick out of the render (estimation noise)
SAME_GRID_SCALE, SAME_GRID_DEGREES = 0.005, 0.1  # closer than this to identity: just crop


class AlignmentError(ValueError):
    """The two images cannot be lined up."""


def fit_size(shape: tuple[int, ...], long_edge: int) -> tuple[int, int]:
    """(width, height) for an image of `shape` with its long edge at most `long_edge`."""
    height, width = shape[:2]
    factor = min(1.0, long_edge / max(height, width))
    return round(width * factor), round(height * factor)


def resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _keypoints(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SIFT positions (in full-size pixels) and descriptors."""
    size = fit_size(image.shape, MATCH_EDGE)
    gray = cv2.cvtColor(resize(image, size), cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)  # hazy renders have too little contrast to match as they are
    points, descriptors = cv2.SIFT_create(nfeatures=4000).detectAndCompute(gray, None)
    if len(points) < MIN_MATCHES:
        raise AlignmentError("too little texture to match")
    scale_back = np.array([image.shape[1] / size[0], image.shape[0] / size[1]])
    return np.float32([p.pt for p in points]) * np.float32(scale_back), descriptors


def estimate_transform(render: np.ndarray, expert: np.ndarray) -> np.ndarray:
    """2x3 similarity transform from expert pixel positions to render pixel positions."""
    render_points, render_descriptors = _keypoints(render)
    expert_points, expert_descriptors = _keypoints(expert)
    pairs = cv2.BFMatcher().knnMatch(expert_descriptors, render_descriptors, k=2)
    good = [best for best, second in pairs if best.distance < 0.75 * second.distance]
    # one expert point per render point: many-to-one matches "fit" a transform of scale zero
    good = list({m.trainIdx: m for m in sorted(good, key=lambda m: -m.distance)}.values())
    if len(good) < MIN_MATCHES:
        raise AlignmentError(f"only {len(good)} keypoint matches")
    cv2.setRNGSeed(0)
    matrix, inliers = cv2.estimateAffinePartial2D(
        expert_points[[m.queryIdx for m in good]],
        render_points[[m.trainIdx for m in good]],
        ransacReprojThreshold=3.0,
        maxIters=20000,
        confidence=0.999,
    )
    if matrix is None or inliers.sum() < MIN_MATCHES:
        raise AlignmentError("no transform explains the keypoint matches")
    return matrix


def _cut_out(render: np.ndarray, shape: tuple[int, ...], matrix: np.ndarray) -> np.ndarray:
    """The part of `render` that an image of `shape` shows under `matrix`."""
    scale = float(np.hypot(*matrix[:, 0]))
    degrees = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    height, width = shape[:2]
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]])
    mapped = corners @ matrix[:, :2].T + matrix[:, 2]
    outside = (
        mapped.min() < -EDGE_SLACK or (mapped > np.array(render.shape[1::-1]) + EDGE_SLACK).any()
    )
    if outside or not 0.5 < scale < 2:
        raise AlignmentError("the expert frame does not lie inside the render")

    if abs(scale - 1) < SAME_GRID_SCALE and abs(degrees) < SAME_GRID_DEGREES:
        centre = np.array([width, height]) / 2
        x, y = np.rint(matrix[:, :2] @ centre + matrix[:, 2] - centre).astype(int)
        if 0 <= x <= render.shape[1] - width and 0 <= y <= render.shape[0] - height:
            return render[y : y + height, x : x + width]  # exact pixels, no resampling

    # turned or rescaled: resample at the render's own resolution
    return cv2.warpAffine(
        render,
        np.hstack([matrix[:, :2] / scale, matrix[:, 2:]]),
        (round(width * scale), round(height * scale)),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )


def _gradient(image: np.ndarray) -> np.ndarray:
    """Edge strength: it barely changes when the tones are retouched."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))


def residual_shift(first: np.ndarray, second: np.ndarray) -> float:
    """Pixels of translation left between two equally sized RGB images (phase correlation)."""
    window = cv2.createHanningWindow(first.shape[1::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(_gradient(first), _gradient(second), window)
    return float(np.hypot(dx, dy))


def align(render: np.ndarray, expert: np.ndarray) -> np.ndarray:
    """The part of `render` that `expert` shows, verified to line up. Raises AlignmentError.

    Same height and width as `expert`, unless the expert image was rescaled; then it keeps the
    render's resolution and only the aspect ratio matches.
    """
    aligned = _cut_out(render, expert.shape, estimate_transform(render, expert))
    size = fit_size(expert.shape, CHECK_EDGE)
    shift = residual_shift(resize(aligned, size), resize(expert, size))
    if shift > MAX_SHIFT:
        raise AlignmentError(f"still {shift:.1f} px off after alignment")
    return aligned
