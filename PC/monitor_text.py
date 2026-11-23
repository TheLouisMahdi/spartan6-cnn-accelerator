"""Antialiased Geist typography for BGR monitor canvases."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

GEIST = Path(__file__).resolve().parents[1] / "assets/fonts/Geist.ttf"


@lru_cache(maxsize=40)
def font(size, bold):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    try:
        face = ImageFont.truetype(str(GEIST), size)
        face.set_variation_by_axes([680 if bold else 500])
        return face
    except OSError:
        return None


@lru_cache(maxsize=768)
def glyph(text, size, bold):
    face = font(size, bold)
    if face is None:
        return None
    from PIL import Image, ImageDraw
    left, top, right, bottom = face.getbbox(text, anchor="ls")
    if right <= left or bottom <= top:
        return left, top, np.empty((0, 0, 1), dtype=np.float32)
    image = Image.new("L", (right-left, bottom-top))
    ImageDraw.Draw(image).text((-left, -top), text, font=face, anchor="ls", fill=255)
    return left, top, np.asarray(image, dtype=np.float32)[..., None] / 255


def text_size(text, size=.6, thickness=1):
    face = font(max(1, round(size*35)), thickness > 1)
    if face is None:
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)[0]
    left, top, right, bottom = face.getbbox(text, anchor="ls")
    return right-left, bottom-top


def draw_text(image, text, x, y, size, color, thickness=1):
    text = str(text)
    mask = glyph(text, max(1, round(size*35)), thickness > 1)
    if mask is None:
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)
        return
    left, top, alpha = mask
    x, y = x + left, y + top
    height, width = alpha.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(image.shape[1], x+width), min(image.shape[0], y+height)
    if x1 > x0 and y1 > y0:
        opacity = alpha[y0-y:y1-y, x0-x:x1-x]
        area = image[y0:y1, x0:x1]
        area[:] = area + (np.asarray(color, dtype=np.float32) - area) * opacity
