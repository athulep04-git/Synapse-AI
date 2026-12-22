
import time
from functools import lru_cache

import cv2
import numpy as np
import pytesseract
from PIL import Image

from config import TESSERACT_PATH


@lru_cache(maxsize=1)
def get_easyocr_reader():
    import easyocr

    # Explicitly use CPU
    return easyocr.Reader(
        ["en"],
        gpu=False
    )


def _as_opencv(image):

    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

        return cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

    array = np.asarray(image)

    if array.ndim == 2:
        return array

    if array.ndim == 3 and array.shape[2] == 3:
        return array

    raise ValueError("Unsupported image format.")


def _run_tesseract(image):

    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    return pytesseract.image_to_string(
        image,
        config="--oem 3 --psm 6"
    )


def _run_easyocr(image):

    reader = get_easyocr_reader()

    results = reader.readtext(
        image,
        detail=0
    )

    return "\n".join(
        str(item) for item in results
    )


def run_ocr(engine, image):

    start = time.perf_counter()

    try:

        image = _as_opencv(image)

        if engine == "Tesseract":
            text = _run_tesseract(image)

        elif engine == "EasyOCR":
            text = _run_easyocr(image)

        else:
            raise ValueError(
                f"Unknown OCR engine: {engine}"
            )

        return {
            "text": str(text).strip(),
            "execution_time": round(
                time.perf_counter() - start,
                4
            ),
            "error": ""
        }

    except Exception as exc:

        return {
            "text": "",
            "execution_time": round(
                time.perf_counter() - start,
                4
            ),
            "error": str(exc)
        }
