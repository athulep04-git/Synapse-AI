
import cv2
import numpy as np
from PIL import Image


def convert_to_opencv(image):
    array = np.array(image)

    if array.ndim == 2:
        return array

    if array.ndim == 3 and array.shape[2] == 3:
        return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)

    if array.ndim == 3 and array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)

    raise ValueError("Unsupported image format.")


def convert_to_pil(image):
    array = np.asarray(image)

    if array.ndim == 2:
        return Image.fromarray(array)

    if array.ndim == 3 and array.shape[2] == 3:
        return Image.fromarray(
            cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        )

    raise ValueError("Unsupported OpenCV image.")


def resize_image(image, width=1800):
    height, current_width = image.shape[:2]

    if current_width <= width:
        return image

    ratio = width / current_width
    new_height = int(height * ratio)

    return cv2.resize(
        image,
        (width, new_height),
        interpolation=cv2.INTER_AREA
    )
