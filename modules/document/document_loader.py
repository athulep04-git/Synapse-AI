
from io import BytesIO
from pathlib import Path

from PIL import Image
import pymupdf


def load_document(source):
    """Load an uploaded image or PDF as RGB PIL images."""

    try:
        filename = source.name.lower()
        file_bytes = source.getvalue()

        if not file_bytes:
            raise ValueError("The uploaded file is empty.")

        if filename.endswith(".pdf"):
            try:
                pdf = pymupdf.open(
                    stream=file_bytes,
                    filetype="pdf"
                )

                images = []

                try:
                    if pdf.page_count == 0:
                        raise ValueError("The PDF contains no pages.")

                    if pdf.page_count > 30:
                        raise ValueError("PDF exceeds the 30-page limit.")

                    for page in pdf:
                        pix = page.get_pixmap(dpi=200)
                        image = Image.open(
                            BytesIO(pix.tobytes("png"))
                        ).convert("RGB")
                        images.append(image)
                finally:
                    pdf.close()

                return images

            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(
                    f"Invalid or unreadable PDF: {exc}"
                ) from exc

        elif filename.endswith((".jpg", ".jpeg", ".png")):
            try:
                image = Image.open(BytesIO(file_bytes))
                image.verify()

                image = Image.open(BytesIO(file_bytes)).convert("RGB")

                return [image]

            except Exception as exc:
                raise ValueError(
                    f"Invalid or unreadable image: {exc}"
                ) from exc

        else:
            raise ValueError(
                "Unsupported format. Upload JPG, JPEG, PNG or PDF."
            )

    except AttributeError as exc:
        raise ValueError("Invalid upload source.") from exc
