
import streamlit as st
import pandas as pd

from modules.document.document_loader import load_document
from modules.document.preprocessing import preprocess_document
from modules.document.comparison import (
    run_comparison,
    comparison_dataframe
)
from modules.document.field_extractor import (
    extract_invoice_fields
)


st.set_page_config(
    page_title="Smart Document Reader",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Smart Document Reader")

st.write(
    "Upload an invoice or scanned document to compare "
    "OCR engines and preprocessing pipelines."
)

uploaded_file = st.file_uploader(
    "Upload invoice or document",
    type=["jpg", "jpeg", "png", "pdf"]
)

ground_truth = st.text_area(
    "Ground-truth text (optional, for OCR evaluation)",
    placeholder="Paste the correct invoice text here..."
)

if uploaded_file:

    if len(uploaded_file.getvalue()) > 20 * 1024 * 1024:
        st.error("File exceeds the 20 MB upload limit.")
        st.stop()

    try:
        images = load_document(uploaded_file)

        st.success(
            f"Document loaded successfully. Pages: {len(images)}"
        )

        for page_number, image in enumerate(images, start=1):

            st.divider()
            st.subheader(f"Page {page_number}")

            with st.expander("Original document", expanded=True):
                st.image(
                    image,
                    caption=f"Original page {page_number}",
                    use_container_width=True
                )

            if st.button(
                f"Run OCR comparison – Page {page_number}",
                key=f"run_{page_number}"
            ):

                with st.spinner(
                    "Running Tesseract and EasyOCR on CPU..."
                ):

                    rows = run_comparison(
                        image,
                        ground_truth if ground_truth.strip() else None
                    )

                successful = [
                    row for row in rows
                    if not row["Error"]
                ]

                if not successful:
                    st.error("All OCR configurations failed.")

                else:

                    st.subheader("OCR comparison")

                    dataframe = comparison_dataframe(rows)

                    st.dataframe(
                        dataframe.drop(
                            columns=["Extracted text"]
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("Extracted text")

                    for index, row in enumerate(rows):

                        title = (
                            f'{row["OCR engine"]} – '
                            f'{row["Preprocessing pipeline"]}'
                        )

                        with st.expander(title):

                            if row["Error"]:
                                st.error(row["Error"])
                            else:
                                st.text_area(
                                    "Recognized text",
                                    row["Extracted text"],
                                    height=180,
                                    key=f"text_{page_number}_{index}"
                                )

                                fields = extract_invoice_fields(
                                    row["Extracted text"]
                                )

                                st.markdown("**Regex extraction**")
                                st.json(fields["Regex"])

                                st.markdown("**Keyword/context extraction**")
                                st.json(fields["Keyword/context"])

                    if ground_truth.strip():

                        st.subheader("OCR accuracy")

                        metrics_df = dataframe[
                            dataframe["Error"] == ""
                        ]

                        st.dataframe(
                            metrics_df[
                                [
                                    "OCR engine",
                                    "Preprocessing pipeline",
                                    "WER",
                                    "CER",
                                    "Word accuracy"
                                ]
                            ],
                            use_container_width=True,
                            hide_index=True
                        )

                        st.caption(
                            "WER and CER are error rates: lower is better. "
                            "Word accuracy is derived from 1 − WER."
                        )

                    st.success("OCR comparison completed.")

    except Exception as exc:
        st.error(f"Document processing failed: {exc}")
