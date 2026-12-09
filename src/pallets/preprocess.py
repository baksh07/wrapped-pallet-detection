"""Test-time image changes for the glare experiment. The model stays the same."""
import cv2
import numpy as np
from PIL import Image


def clahe(im: Image.Image, clip: float = 2.0, tiles: int = 8) -> Image.Image:
    lab = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def lower_exposure(im: Image.Image, gamma: float = 1.6) -> Image.Image:
    a = np.asarray(im).astype(np.float32) / 255.0
    return Image.fromarray((np.power(a, gamma) * 255).astype(np.uint8))


PREPROCESS = {"clahe": clahe, "lower_exposure": lower_exposure}
