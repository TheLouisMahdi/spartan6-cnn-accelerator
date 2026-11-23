"""Eye crop geometry shared by the live detector and adjustment profile."""
import math
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "RESULTS/models/face_landmarker.task"
EYE_CORNERS = {"left": (263, 362), "right": (33, 133)}  # Subject's sides.
CROP_WIDTH_MULTIPLIER = 1.6
LID_PAIRS = {"left": ((385, 380), (387, 373)), "right": ((158, 153), (160, 144))}
MIN_EYE_SPAN_PX = 10
MAX_CLOSED_APERTURE = 0.16
MIN_BLINK_COEFFICIENT = 0.60


def eye_readings(image, landmarks, blendshapes):
    """Return (aperture ratio, blink coefficient) for each subject-side eye."""
    height, width = image.shape[:2]
    blink_scores = {item.category_name: item.score for item in blendshapes}

    def distance(first, second):
        a, b = landmarks[first], landmarks[second]
        return math.hypot((a.x - b.x) * width, (a.y - b.y) * height)

    def reading(side):
        blink = blink_scores.get("eyeBlink" + side.title())
        if blink is None or not 0 <= blink <= 1:
            return None
        corners, pairs = EYE_CORNERS[side], LID_PAIRS[side]
        if len(landmarks) <= max(*corners, *pairs[0], *pairs[1]):
            return None
        span = distance(*corners)
        if not math.isfinite(span) or span < MIN_EYE_SPAN_PX:
            return None
        aperture = sum(distance(*pair) for pair in pairs) / (2 * span)
        return (aperture, blink) if math.isfinite(aperture) else None

    return reading("left"), reading("right")


def supported_closures(readings):
    return tuple(reading is not None and reading[0] <= MAX_CLOSED_APERTURE
                 and reading[1] >= MIN_BLINK_COEFFICIENT for reading in readings)


def eye_box(frame, landmarks, corners):
    """Return exclusive pixel bounds for one eye, or None."""
    image_height, image_width = frame.shape[:2]
    if len(landmarks) <= max(corners):
        return None
    a, b = (landmarks[index] for index in corners)
    # Measure in original-image pixels, before any rounding or resizing.
    ax, ay = a.x * image_width, a.y * image_height
    bx, by = b.x * image_width, b.y * image_height
    if not all(math.isfinite(value) for value in (ax, ay, bx, by)):
        return None
    crop_width = CROP_WIDTH_MULTIPLIER * math.hypot(bx - ax, by - ay)
    crop_height = crop_width / 2.0
    if crop_height < 1.0:
        return None
    center_x, center_y = (ax + bx) / 2.0, (ay + by) / 2.0
    left, right = center_x - crop_width / 2.0, center_x + crop_width / 2.0
    top, bottom = center_y - crop_height / 2.0, center_y + crop_height / 2.0
    # Strict policy: reject ANY out-of-image extent; never shift or pad it.
    if not (0 <= left < right <= image_width and 0 <= top < bottom <= image_height):
        return None
    # Quantize height to the nearest pixel and width to twice that height, so
    # the actual pixel crop also stays exactly 2:1. Round its origin to the
    # nearest pixel (ties upward). The ideal geometry above remains 1.6 * distance;
    # rasterization changes width by at most 1 px and center by at most 0.5 px.
    pixel_height = math.floor(crop_height + 0.5)
    pixel_width = 2 * pixel_height
    x0 = math.floor(center_x - pixel_width / 2.0 + 0.5)
    y0 = math.floor(center_y - pixel_height / 2.0 + 0.5)
    x1, y1 = x0 + pixel_width, y0 + pixel_height
    if not (0 <= x0 < x1 <= image_width and 0 <= y0 < y1 <= image_height):
        return None
    return x0, y0, x1, y1


def color_eye_rois(frame, landmarks, return_boxes=False, square=False):
    """Reuse canonical eye bounds, retaining original BGR pixels for the OMZ CNN."""
    rois, boxes = {}, {}
    for side, corners in EYE_CORNERS.items():
        box = eye_box(frame, landmarks, corners)
        if box is not None:
            x0, y0, x1, y1 = box
            if square:
                width=x1-x0
                center=(y0+y1)/2
                y0=round(center-width/2)
                y1=y0+width
                if y0<0 or y1>frame.shape[0]:
                    continue
                box=(x0,y0,x1,y1)
            rois[side] = frame[y0:y1, x0:x1].copy()
            boxes[side] = box
    return (rois, boxes) if return_boxes else rois
