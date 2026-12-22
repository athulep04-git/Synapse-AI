import streamlit as st

st.set_page_config(
    page_title="Synapse AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧠 Synapse AI")
st.subheader("An Integrated Artificial Intelligence Platform")

st.write(
    "Synapse AI brings together four AI Engineering applications "
    "into a single platform, demonstrating document intelligence, "
    "machine learning, natural language processing, RAG and computer vision."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Smart Document Reader")
    st.write(
        "Extract and analyze text from documents using OCR "
        "and OpenCV image preprocessing."
    )

    st.subheader("💬 Customer Feedback Intelligence")
    st.write(
        "Analyze customer feedback, identify sentiment "
        "and classify feedback into relevant categories."
    )

with col2:
    st.subheader("🤖 Intelligent Document QA")
    st.write(
        "Upload documents and ask questions using "
        "semantic search, BM25 and Retrieval-Augmented Generation."
    )

    st.subheader("🔍 Smart Object Detection")
    st.write(
        "Detect and identify objects in images using "
        "OpenCV and YOLOv8."
    )

st.divider()

st.info(
    "Select any of the four AI applications from the sidebar "
    "to explore its functionality."
)

st.caption("Synapse AI | AI Engineering Project")