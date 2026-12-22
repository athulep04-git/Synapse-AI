
import re


FIELDS = (
    "Vendor name",
    "Invoice number",
    "Invoice date",
    "Total amount"
)


def _clean(value):
    return re.sub(r"\s+", " ", value).strip(" :-#\t")


def _find(pattern, text):
    match = re.search(
        pattern,
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    return _clean(match.group(1)) if match else "Missing"


def extract_regex(text):
    text = text or ""

    return {
        "Vendor name": _find(
            r"(?:vendor|seller|bill(?:ed)?\s+from|from)"
            r"\s*[:\-]?\s*([A-Za-z][A-Za-z0-9 &.,'-]{2,})",
            text
        ),

        "Invoice number": _find(
            r"(?:(?:invoice|inv)[\s_-]*(?:no|number|#)\s*[:#\-]?"
            r"|(?:invoice|inv)\s*[:#\-]\s*)"
            r"([A-Z0-9][A-Z0-9-]*)",
            text
        ),

        "Invoice date": _find(
            r"(?:invoice\s+date|date)\s*[:\-]?\s*"
            r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
            r"|\d{4}[/-]\d{1,2}[/-]\d{1,2})",
            text
        ),

        "Total amount": _find(
            r"(?:grand\s+total|invoice\s+total|total\s+due|"
            r"amount\s+due|balance\s+due|total)"
            r"\s*[:\-]?\s*"
            r"([$\u20ac\u00a3\u20b9]?\s*\d[\d,]*(?:\.\d{1,2})?)",
            text
        )
    }


def _context_value(lines, labels, next_line=False):

    for index, line in enumerate(lines):

        lower = line.lower()

        for label in labels:

            position = lower.find(label)

            if position >= 0:

                after = line[position + len(label):]
                after = re.sub(
                    r"^[\s:#\-]*",
                    "",
                    after
                )

                if after:
                    return _clean(after)

                if next_line and index + 1 < len(lines):
                    return _clean(lines[index + 1])

    return "Missing"


def extract_keyword_context(text):

    lines = [
        line.strip()
        for line in (text or "").splitlines()
        if line.strip()
    ]

    return {
        "Vendor name": _context_value(
            lines,
            ("vendor", "seller", "bill from", "from"),
            True
        ),

        "Invoice number": _context_value(
            lines,
            ("invoice number", "invoice no", "invoice #", "inv no"),
            True
        ),

        "Invoice date": _context_value(
            lines,
            ("invoice date", "date"),
            True
        ),

        "Total amount": _context_value(
            lines,
            ("grand total", "invoice total", "total due",
             "amount due", "balance due", "total"),
            True
        )
    }


def extract_invoice_fields(text):

    return {
        "Regex": extract_regex(text),
        "Keyword/context": extract_keyword_context(text)
    }
