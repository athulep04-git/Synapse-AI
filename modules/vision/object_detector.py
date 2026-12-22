import cv2
import time
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path):
        self.model = YOLO(str(model_path))

    def detect(self, image, confidence=0.25):

        start_time = time.perf_counter()

        results = self.model.predict(
            source=image,
            conf=confidence,
            device="cpu",
            verbose=False
        )

        result = results[0]
        output = image.copy()
        counts = {}

        for box in result.boxes:
            class_id = int(box.cls[0])
            label = self.model.names[class_id]
            score = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            counts[label] = counts.get(label, 0) + 1

            cv2.rectangle(
                output, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                output,
                f"{label} {score:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return {
            "image": output,
            "counts": counts,
            "total_objects": sum(counts.values()),
            "inference_time": time.perf_counter() - start_time
        }