
import streamlit as st

st.set_page_config(
    page_title="DeliveryCare AI",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📦 DeliveryCare AI")
st.subheader("Intelligent Delivery Support and Document Analysis")

st.write(
    "An AI-powered application combining document processing, "
    "customer feedback intelligence, document question answering "
    "and computer vision."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Smart Document Reader")
    st.write("Extract invoice information using OCR and OpenCV.")

    st.subheader("💬 Customer Feedback Intelligence")
    st.write("Analyze customer sentiment and complaint categories.")

with col2:
    st.subheader("🤖 Intelligent Document QA")
    st.write("Ask questions about uploaded documents using RAG.")

    st.subheader("🔍 Smart Object Detection")
    st.write("Detect and analyze objects using YOLO and OpenCV.")

st.divider()

st.info(
    "Select one of the four project modules from the sidebar "
    "to begin."
)

st.caption("DeliveryCare AI | AI Engineering Mini Project")
