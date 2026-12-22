
import pandas as pd

from modules.document.preprocessing import preprocess_document
from modules.document.ocr import run_ocr
from modules.document.evaluation import calculate_ocr_metrics


ENGINES = ("Tesseract", "EasyOCR")
PIPELINES = ("Pipeline A", "Pipeline B")


def run_comparison(image, ground_truth=None):

    rows = []

    # Preprocess each pipeline once.
    processed_images = {}

    for pipeline in PIPELINES:
        try:
            processed_images[pipeline] = preprocess_document(
                image,
                pipeline
            )
        except Exception as exc:
            processed_images[pipeline] = None

            for engine in ENGINES:
                rows.append({
                    "OCR engine": engine,
                    "Preprocessing pipeline": pipeline,
                    "Extracted text": "",
                    "Execution time": 0.0,
                    "WER": None,
                    "CER": None,
                    "Word accuracy": None,
                    "Error": str(exc)
                })

    for engine in ENGINES:

        for pipeline in PIPELINES:

            processed = processed_images[pipeline]

            if processed is None:
                continue

            result = run_ocr(
                engine,
                processed
            )

            row = {
                "OCR engine": engine,
                "Preprocessing pipeline": pipeline,
                "Extracted text": result["text"],
                "Execution time": result["execution_time"],
                "WER": None,
                "CER": None,
                "Word accuracy": None,
                "Error": result["error"]
            }

            if ground_truth and not result["error"]:

                try:
                    metrics = calculate_ocr_metrics(
                        result["text"],
                        ground_truth
                    )

                    row.update(metrics)

                except Exception as exc:
                    row["Error"] = str(exc)

            rows.append(row)

    return rows


def comparison_dataframe(rows):

    columns = [
        "OCR engine",
        "Preprocessing pipeline",
        "Execution time",
        "WER",
        "CER",
        "Word accuracy",
        "Error",
        "Extracted text"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )
