import os
import tempfile
import streamlit as st

from modules.rag.document_loader import load_document
from modules.rag.chunking import create_chunks
from modules.rag.retriever import SemanticRetriever
from modules.rag.bm25_retriever import BM25Retriever
from modules.rag.qa_engine import QAEngine


st.title("📄 Intelligent Document QA")
st.write("Upload a PDF or TXT document and ask questions based on its content.")

@st.cache_resource
def load_qa_model():
    return QAEngine()


def build_retriever(chunks, method):
    if method == "FAISS Semantic Search":
        retriever = SemanticRetriever()
    else:
        retriever = BM25Retriever()

    retriever.build_index(chunks)
    return retriever


retrieval_method = st.selectbox(
    "Retrieval method",
    ["FAISS Semantic Search", "BM25 Keyword Search"]
)

uploaded_file = st.file_uploader(
    "Upload PDF or TXT",
    type=["pdf", "txt"],
    key="rag_document"
)

if uploaded_file is not None:

    file_extension = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=file_extension
    ) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_path = temp_file.name

    try:
        with st.spinner("Reading and processing document..."):
            documents = load_document(temp_path)

            if not documents:
                st.error("No readable text found in the document.")
                st.stop()

            chunks = create_chunks(documents)

        st.success(
            f"Loaded {len(documents)} pages/sections and "
            f"created {len(chunks)} chunks."
        )

        with st.spinner("Building retrieval index..."):
            retriever = build_retriever(chunks, retrieval_method)

        st.success("Document is ready for questions.")

        question = st.text_input(
            "Ask a question about your document"
        )

        if st.button("Get Answer", type="primary"):

            if not question.strip():
                st.warning("Please enter a question.")

            else:
                with st.spinner("Searching and generating answer..."):

                    retrieved_chunks = retriever.search(
                        question,
                        top_k=5
                    )

                    if not retrieved_chunks:
                        result = {
                            "answer": "The information could not be found in the document.",
                            "sources": []
                        }

                    else:
                        qa = load_qa_model()

                        result = qa.generate_answer(
                            question,
                            retrieved_chunks
                        )

                st.subheader("Answer")
                st.write(result["answer"])

                if result["sources"]:
                    st.subheader("Source References")

                    for source in result["sources"]:
                        with st.expander(
                            f"Page {source['page']} | "
                            f"Chunk {source['chunk_id']}"
                        ):
                            st.write(source["text"])
                else:
                    st.info("No relevant source passages found.")

    except Exception as error:
        st.error(f"Document QA error: {error}")

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

else:
    st.info("Upload a PDF or TXT document to get started.")