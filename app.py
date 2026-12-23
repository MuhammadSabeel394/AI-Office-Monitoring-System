
import streamlit as st
import cv2
import pandas as pd
import tempfile
import os
import av

from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from detection import OfficeDetection


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Office Monitoring System",
    page_icon="🏢",
    layout="wide"
)

st.title("🏢 AI Office Attendance & Activity Monitoring")
st.write(
    "Monitor office activity using image detection, "
    "video analysis and live camera."
)


# ---------------------------------
# LOAD AI MODEL
# ---------------------------------

@st.cache_resource
def load_detector():
    return OfficeDetection()


detector = load_detector()


# ---------------------------------
# DASHBOARD FUNCTIONS
# ---------------------------------

def show_dashboard(df):

    if df.empty:
        st.info("No employees detected.")
        return

    total = len(df)
    mobile = (df["Status"] == "USING MOBILE").sum()
    laptop = (df["Status"] == "LAPTOP ACTIVITY").sum()
    present = (df["Status"] == "PRESENT").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("People Detected", total)
    col2.metric("Laptop Activity", laptop)
    col3.metric("Using Mobile", mobile)
    col4.metric("Present", present)

    st.subheader("Employee Activity")
    st.dataframe(df, use_container_width=True)


# ---------------------------------
# VIDEO PROCESSOR FOR LIVE CAMERA
# ---------------------------------

class LiveCameraProcessor(VideoProcessorBase):

    def __init__(self):
        self.detector = OfficeDetection()

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        output, results = self.detector.detect(
            image,
            tracking=True
        )

        return av.VideoFrame.from_ndarray(
            output,
            format="bgr24"
        )


# ---------------------------------
# NAVIGATION
# ---------------------------------

mode = st.sidebar.radio(
    "Select Monitoring Mode",
    [
        "Image Detection",
        "Video Detection",
        "Live Camera"
    ]
)


# =================================
# IMAGE DETECTION
# =================================

if mode == "Image Detection":

    st.header("📷 Image Detection")

    uploaded_image = st.file_uploader(
        "Upload an office image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

        if st.button("Detect Objects", type="primary"):

            with st.spinner("Analyzing image..."):

                output, results = detector.detect(
                    cv2.cvtColor(
                        __import__("numpy").array(image),
                        cv2.COLOR_RGB2BGR
                    )
                )

            st.subheader("Detection Result")

            st.image(
                cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                use_container_width=True
            )

            show_dashboard(results)

            _, encoded = cv2.imencode(".jpg", output)

            st.download_button(
                "Download Detected Image",
                data=encoded.tobytes(),
                file_name="detected_image.jpg",
                mime="image/jpeg"
            )


# =================================
# VIDEO DETECTION
# =================================

elif mode == "Video Detection":

    st.header("🎥 Video Detection")

    uploaded_video = st.file_uploader(
        "Upload an office video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video:

        st.video(uploaded_video)

        if st.button("Process Video", type="primary"):

            with tempfile.TemporaryDirectory() as temp_dir:

                input_path = os.path.join(
                    temp_dir,
                    "input_video.mp4"
                )

                output_path = os.path.join(
                    temp_dir,
                    "detected_video.mp4"
                )

                with open(input_path, "wb") as file:
                    file.write(uploaded_video.getvalue())

                cap = cv2.VideoCapture(input_path)

                fps = cap.get(cv2.CAP_PROP_FPS)
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if fps <= 0:
                    fps = 25

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                progress = st.progress(0)
                status_text = st.empty()

                all_results = []
                frame_count = 0

                while cap.isOpened():

                    ret, frame = cap.read()

                    if not ret:
                        break

                    output, results = detector.detect(
                        frame,
                        tracking=True
                    )

                    writer.write(output)

                    if not results.empty:
                        all_results.extend(
                            results.to_dict("records")
                        )

                    frame_count += 1

                    if total_frames > 0:
                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

                    status_text.write(
                        f"Processing frame {frame_count} "
                        f"of {total_frames}"
                    )

                cap.release()
                writer.release()

                st.success("Video processing completed!")

                if os.path.exists(output_path):

                    with open(output_path, "rb") as file:
                        video_bytes = file.read()

                    st.subheader("Processed Video")

                    st.video(video_bytes)

                    st.download_button(
                        "Download Detected Video",
                        data=video_bytes,
                        file_name="detected_video.mp4",
                        mime="video/mp4"
                    )

                if all_results:

                    df = pd.DataFrame(all_results)

                    st.subheader("Detection Summary")

                    # Count unique tracked IDs where available
                    st.write(
                        "Unique tracked employees:",
                        df["Employee ID"].nunique()
                    )

                    st.dataframe(
                        df,
                        use_container_width=True
                    )

                else:
                    st.warning("No people were detected.")

# =================================
# LIVE CAMERA
# =================================

elif mode == "Live Camera":

    st.header("📹 Live Office Camera")

    st.info(
        "Allow camera access in your browser when prompted. "
        "The live camera runs through your browser connection."
    )

    webrtc_streamer(
        key="office-live-camera",
        video_processor_factory=LiveCameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )


# ---------------------------------
# DISCLAIMER
# ---------------------------------

st.divider()

st.caption(
    "Educational monitoring system. Activity labels are "
    "visual estimates and should not be treated as proof "
    "of employee productivity or attendance."
)
