
import cv2


def preprocess_image(image):
    # Resize image
    resized = cv2.resize(image, (640, 640))

    # Convert BGR to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binary thresholding
    _, threshold = cv2.threshold(
        blurred, 127, 255, cv2.THRESH_BINARY
    )

    # Canny edge detection
    edges = cv2.Canny(blurred, 100, 200)

    # Center crop
    height, width = resized.shape[:2]

    crop_size = 400
    x_start = (width - crop_size) // 2
    y_start = (height - crop_size) // 2

    cropped = resized[
        y_start:y_start + crop_size,
        x_start:x_start + crop_size
    ]

    return {
        "Original": resized,
        "RGB": rgb,
        "Grayscale": gray,
        "Blurred": blurred,
        "Threshold": threshold,
        "Edges": edges,
        "Center Crop": cropped
    }
