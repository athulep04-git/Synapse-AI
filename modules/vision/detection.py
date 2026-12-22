
import cv2


def detect_contours(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Thresholding method
    _, threshold = cv2.threshold(
        blurred, 127, 255, cv2.THRESH_BINARY
    )

    contours_threshold, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    threshold_result = image.copy()

    cv2.drawContours(
        threshold_result,
        contours_threshold,
        -1,
        (0, 255, 0),
        2
    )

    # Canny edge detection method
    edges = cv2.Canny(blurred, 100, 200)

    contours_edges, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    edge_result = image.copy()

    cv2.drawContours(
        edge_result,
        contours_edges,
        -1,
        (255, 0, 0),
        2
    )

    return {
        "Threshold Contours": threshold_result,
        "Canny Contours": edge_result,
        "Threshold Count": len(contours_threshold),
        "Canny Count": len(contours_edges)
    }
