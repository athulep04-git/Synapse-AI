
import cv2
import numpy as np
from PIL import Image

from modules.document.image_utils import (
    convert_to_opencv,
    resize_image
)


def _to_bgr(image):
    if isinstance(image, Image.Image):
        return convert_to_opencv(image)

    array = np.asarray(image)

    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)

    if array.ndim == 3 and array.shape[2] == 3:
        return array

    raise ValueError("Invalid image format.")


def preprocess_pipeline_a(image):
    """Resize, grayscale and Otsu threshold."""

    image = resize_image(_to_bgr(image))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    _, processed = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return processed


def preprocess_pipeline_b(image):
    """Resize, denoise, deskew and adaptive threshold."""

    image = resize_image(_to_bgr(image))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    denoised = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    coordinates = np.column_stack(
        np.where(denoised < 150)
    )

    if len(coordinates) > 100:
        angle = cv2.minAreaRect(
            coordinates.astype(np.float32)
        )[-1]

        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 15:
            height, width = denoised.shape

            center = (
                width // 2,
                height // 2
            )

            matrix = cv2.getRotationMatrix2D(
                center,
                angle,
                1.0
            )

            denoised = cv2.warpAffine(
                denoised,
                matrix,
                (width, height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )

    processed = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    return processed


def preprocess_document(image, pipeline="Pipeline A"):

    if pipeline == "Pipeline A":
        return preprocess_pipeline_a(image)

    if pipeline == "Pipeline B":
        return preprocess_pipeline_b(image)

    raise ValueError(f"Unknown pipeline: {pipeline}")
