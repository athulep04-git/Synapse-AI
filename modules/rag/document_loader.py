
import pymupdf


def load_pdf(file_path):
    documents = []

    pdf = pymupdf.open(file_path)

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text").strip()

        if text:
            documents.append({
                "text": text,
                "page": page_number
            })

    pdf.close()
    return documents


def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read().strip()

    if not text:
        return []

    return [{
        "text": text,
        "page": None
    }]


def load_document(file_path):
    file_path = str(file_path).lower()

    if file_path.endswith(".pdf"):
        return load_pdf(file_path)

    elif file_path.endswith(".txt"):
        return load_txt(file_path)

    else:
        raise ValueError("Unsupported file format. Upload PDF or TXT.")
