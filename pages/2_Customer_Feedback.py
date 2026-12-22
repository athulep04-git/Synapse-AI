import pandas as pd
import streamlit as st

from modules.feedback.analyzer import analyze_feedback


st.title("💬 Customer Feedback Intelligence")
st.write(
    "Analyze customer sentiment and identify complaint categories "
    "using NLP and Machine Learning."
)

option = st.radio(
    "Choose input type",
    ["Single Feedback", "Batch Feedback"],
    horizontal=True
)

if option == "Single Feedback":

    feedback = st.text_area(
        "Enter customer feedback",
        placeholder="Example: My delivery was late and the product was damaged."
    )

    if st.button("Analyze Feedback", type="primary"):

        if feedback.strip():

            with st.spinner("Analyzing feedback..."):
                result = analyze_feedback(feedback)

            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Sentiment", result["sentiment"])
                st.write(
                    f"Confidence: {result['sentiment_confidence']:.2f}%"
                )

            with col2:
                st.metric("Category", result["category"])
                st.write(
                    f"Confidence: {result['category_confidence']:.2f}%"
                )

        else:
            st.warning("Please enter feedback.")

else:

    uploaded_file = st.file_uploader(
        "Upload CSV containing a 'feedback' column",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            if "feedback" not in df.columns:
                st.error("CSV must contain a column named 'feedback'.")

            else:
                st.write("Preview of uploaded data:")
                st.dataframe(df.head(), use_container_width=True)

                if st.button("Analyze Batch", type="primary"):

                    results = []

                    progress = st.progress(0)
                    total = len(df)

                    for index, feedback in enumerate(
                        df["feedback"].fillna("").astype(str)
                    ):

                        if not feedback.strip():
                            results.append({
                                "feedback": feedback,
                                "sentiment": "Unknown",
                                "sentiment_confidence": 0,
                                "category": "Unknown",
                                "category_confidence": 0
                            })

                        else:
                            result = analyze_feedback(feedback)

                            results.append({
                                "feedback": feedback,
                                **result
                            })

                        progress.progress((index + 1) / total)

                    result_df = pd.DataFrame(results)

                    st.subheader("Batch Analysis Results")
                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    csv = result_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Results",
                        csv,
                        "feedback_analysis.csv",
                        "text/csv"
                    )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")