import cv2
import numpy as np
import streamlit as st

from pathlib import Path
from PIL import Image

from modules.vision.preprocessing import preprocess_image
from modules.vision.detection import detect_contours
from modules.vision.object_detector import ObjectDetector


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models" / "vision"


st.title("🔍 Smart Object Detection")
st.write(
    "Image preprocessing, OpenCV contour detection "
    "and YOLO object detection."
)


@st.cache_resource
def load_detector(model_name):
    return ObjectDetector(MODEL_DIR / model_name)


input_mode = st.radio(
    "Select Image Input",
    ["Upload Image", "Capture from Camera"],
    horizontal=True
)

image = None

if input_mode == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="object_image"
    )

    if uploaded_file:
        image = np.array(
            Image.open(uploaded_file).convert("RGB")
        )

else:
    camera_image = st.camera_input("Take a picture")

    if camera_image:
        image = np.array(
            Image.open(camera_image).convert("RGB")
        )


if image is not None:

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    st.subheader("Original Image")
    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        use_container_width=True
    )

    tab1, tab2, tab3 = st.tabs([
        "Preprocessing",
        "Contour Detection",
        "YOLO Detection"
    ])

    with tab1:

        st.subheader("Image Preprocessing")

        processed = preprocess_image(image)
        columns = st.columns(3)

        for index, (name, result) in enumerate(processed.items()):

            with columns[index % 3]:

                if name in ["Original", "RGB"]:
                    st.image(
                        result,
                        caption=name,
                        use_container_width=True
                    )
                else:
                    st.image(
                        result,
                        caption=name,
                        use_container_width=True,
                        clamp=True
                    )

    with tab2:

        st.subheader("OpenCV Contour Detection")

        contours = detect_contours(image)

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                contours["Threshold Contours"],
                channels="BGR",
                caption="Threshold Contours",
                use_container_width=True
            )
            st.metric(
                "Threshold Contour Count",
                contours["Threshold Count"]
            )

        with col2:
            st.image(
                contours["Canny Contours"],
                channels="BGR",
                caption="Canny Contours",
                use_container_width=True
            )
            st.metric(
                "Canny Contour Count",
                contours["Canny Count"]
            )

        st.info(
            "Contour counts represent shapes, not semantic object counts."
        )

    with tab3:

        st.subheader("YOLO Object Detection")

        model_name = st.selectbox(
            "Choose YOLO model",
            ["yolov8n.pt", "yolov8s.pt"]
        )

        confidence = st.slider(
            "Confidence Threshold",
            0.05, 0.95, 0.25, 0.05
        )

        if st.button("Run YOLO Detection", type="primary"):

            with st.spinner(f"Running {model_name} on CPU..."):

                detector = load_detector(model_name)
                result = detector.detect(image, confidence)

            st.image(
                cv2.cvtColor(
                    result["image"], cv2.COLOR_BGR2RGB
                ),
                caption=f"Detection Result — {model_name}",
                use_container_width=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Objects", result["total_objects"])

            with col2:
                st.metric(
                    "Inference Time",
                    f'{result["inference_time"]:.3f} seconds'
                )

            st.subheader("Object Counts")

            if result["counts"]:
                st.dataframe(
                    [
                        {"Object": name, "Count": count}
                        for name, count in result["counts"].items()
                    ],
                    use_container_width=True
                )
            else:
                st.warning("No objects detected.")