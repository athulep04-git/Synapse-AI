
import re
import jiwer


def _normalize(value):
    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


def calculate_ocr_metrics(extracted_text, ground_truth):

    if not ground_truth or not str(ground_truth).strip():
        raise ValueError("Ground truth is required.")

    extracted_text = extracted_text or ""

    wer = jiwer.wer(
        str(ground_truth),
        str(extracted_text)
    )

    cer = jiwer.cer(
        str(ground_truth),
        str(extracted_text)
    )

    return {
        "WER": round(float(wer), 4),
        "CER": round(float(cer), 4),
        "Word accuracy": round(
            max(0.0, 1.0 - wer),
            4
        )
    }


def evaluate_field_extraction(predicted, ground_truth):

    true_positive = 0
    false_positive = 0
    false_negative = 0

    field_results = {}

    fields = (
        "Vendor name",
        "Invoice number",
        "Invoice date",
        "Total amount"
    )

    for field in fields:

        predicted_value = predicted.get(field, "Missing")
        truth_value = ground_truth.get(field, "Missing")

        predicted_missing = _normalize(
            predicted_value
        ) in ("", "missing")

        truth_missing = _normalize(
            truth_value
        ) in ("", "missing")

        matched = (
            not predicted_missing
            and not truth_missing
            and _normalize(predicted_value)
            == _normalize(truth_value)
        )

        if matched:
            true_positive += 1

        elif not predicted_missing and truth_missing:
            false_positive += 1

        elif predicted_missing and not truth_missing:
            false_negative += 1

        elif not predicted_missing and not truth_missing:
            false_positive += 1
            false_negative += 1

        field_results[field] = (
            "Match" if matched else "Mismatch"
        )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "Field results": field_results
    }
