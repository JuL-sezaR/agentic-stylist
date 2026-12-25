import numpy as np
from PIL import Image

from eval.magicbrush import mask_from_rgba


def test_the_transparent_part_is_the_mask():
    rgba = np.full((4, 4, 4), 255, np.uint8)
    rgba[:2, :2, 3] = 0

    mask = mask_from_rgba(Image.fromarray(rgba), (8, 8))

    assert mask.dtype == bool and mask[:4, :4].all() and mask.sum() == 16
