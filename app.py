import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import tempfile

from pose_pipeline import analyze_video
from annotated_video import create_annotated_video
from generate_report import generate_report

st.set_page_config(
    page_title="Basketball Shot Analyzer",
    page_icon="🏀",
    layout="wide"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #081321 0%, #101f33 55%, #172b40 100%);
        color: #F1F5F9;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: #FFFFFF !important;
        font-size: 2.7rem !important;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    h2, h3 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetric"] {
    background: linear-gradient(145deg, #1B344D, #14263B);
    border: 1px solid #34516C;
    border-top: 3px solid #F28C28;
    padding: 22px;
    border-radius: 14px;
    min-height: 125px;
    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.15);
    }

    [data-testid="stMetricLabel"] {
        color: #AFC2D8 !important;
    }

    [data-testid="stMetricValue"] {
        color: #FF9F43 !important;
        font-weight: 800;
    }

    .stButton > button {
        background: #F28C28;
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background: #FFAA4C;
        color: #081321;
        border: none;
    }

    [data-testid="stDownloadButton"] > button {
        background: #172B40;
        color: #FFFFFF;
        border: 1px solid #F28C28;
        border-radius: 10px;
        font-weight: 600;
    }

    [data-testid="stFileUploader"] {
        background: #14263B;
        border: 1px dashed #F28C28;
        border-radius: 14px;
        padding: 12px;
    }

    [data-testid="stSidebar"] {
        background: #0B1726;
    }

    hr {
        border-color: #29435E;
    }
</style>
""", unsafe_allow_html=True)
st.title("Basketball Shot Analyzer")
st.caption("AI-powered basketball shooting motion analysis")

st.sidebar.header("Upload Video")

uploaded_file = st.sidebar.file_uploader(
    "Choose a basketball video",
    type=["mp4", "mov", "avi", "mkv"]
)

if uploaded_file is not None:

    st.video(uploaded_file)

    if st.button("Analyze Shooting Motion", type="primary"):

        with tempfile.TemporaryDirectory() as temp_dir:

            video_path = Path(temp_dir) / uploaded_file.name
            csv_path = Path(temp_dir) / "analysis_results.csv"
            annotated_path = Path(temp_dir) / "annotated_video.mp4"
            report_path = Path(temp_dir) / "basketball_analysis_report.pdf"

            video_path.write_bytes(uploaded_file.getvalue())

            progress = st.progress(0)
            status = st.empty()

            try:
                status.info("Analyzing video with MediaPipe...")

                analyze_video(video_path, csv_path)

                data = pd.read_csv(csv_path)

                progress.progress(60)
                status.info("Generating annotated video...")

                create_annotated_video(
                    video_path,
                    csv_path,
                    annotated_path
                )

                progress.progress(85)
                status.info("Generating PDF report...")

                generate_report(
                    csv_path,
                    video_path,
                    report_path
                )

                progress.progress(100)
                status.success("Analysis completed successfully!")

                st.session_state["analysis_data"] = data
                st.session_state["analysis_csv"] = data.to_csv(index=False)
                st.session_state["annotated_video"] = annotated_path.read_bytes()
                st.session_state["analysis_pdf"] = report_path.read_bytes()

            except Exception as error:
                status.error(f"Analysis failed: {error}")

if "analysis_data" in st.session_state:

    data = st.session_state["analysis_data"]

    st.divider()
    st.header("Analysis Dashboard")

    valid_count = (data["tracking_status"] == "Valid").sum()
    invalid_count = (data["tracking_status"] == "Invalid").sum()

    valid_angles = pd.to_numeric(
        data["elbow_angle"], errors="coerce"
    ).dropna()

    st.markdown("### Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Frames",
            f"{len(data):,}"
        )

    with col2:
        st.metric(
            "Valid Tracking",
            f"{int(valid_count):,}"
        )

    with col3:
        st.metric(
            "Invalid Tracking",
            f"{int(invalid_count):,}"
        )

    with col4:
        average_angle = (
            f"{valid_angles.mean():.2f}"
            if not valid_angles.empty
            else "N/A"
        )

        st.metric(
            "Average Elbow Angle (degrees)",
            average_angle
        )

    st.subheader("Elbow Angle Over Time")

    angle_data = data.copy()

    angle_data["elbow_angle"] = pd.to_numeric(
        angle_data["elbow_angle"], errors="coerce"
    )

    angle_data["smoothed_angle"] = pd.to_numeric(
        angle_data["smoothed_angle"], errors="coerce"
    )

    fig = px.line(
        angle_data,
        x="timestamp_ms",
        y=["elbow_angle", "smoothed_angle"],
        labels={
            "timestamp_ms": "Time (ms)",
            "value": "Elbow Angle (degrees)",
            "variable": "Measurement"
        },
        title="2D Elbow Angle Analysis",
        template="plotly_dark"
    )

    fig.update_layout(
        paper_bgcolor="#172B40",
        plot_bgcolor="#172B40",
        font=dict(color="#E2E8F0"),
        margin=dict(l=25, r=25, t=65, b=25),
        xaxis=dict(gridcolor="#29435E"),
        yaxis=dict(gridcolor="#29435E")
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Movement Phase Distribution")

    phase_counts = data["phase"].fillna("Unknown").value_counts()

    phase_fig = px.pie(
        values=phase_counts.values,
        names=phase_counts.index,
        title="Movement Labels",
        template="plotly_dark"
    )

    phase_fig.update_layout(
        paper_bgcolor="#172B40",
        plot_bgcolor="#172B40",
        font=dict(color="#E2E8F0"),
        margin=dict(l=25, r=25, t=65, b=25),
        legend=dict(font=dict(color="#E2E8F0"))
    )

    st.plotly_chart(phase_fig, width="stretch")

    if "annotated_video" in st.session_state:

        st.divider()
        st.header("Annotated Shooting Video")

        st.caption(
            "Review the detected shooting movement, joint tracking "
            "and calculated measurements."
        )

        with st.container(border=True):
            st.video(st.session_state["annotated_video"])

    st.divider()
    st.header("Export Center")

    st.caption(
        "Download the results of your basketball shooting analysis."
    )

    export1, export2, export3 = st.columns(3)

    with export1:
        with st.container(border=True):
            st.markdown("### Annotated Video")
            st.caption("MP4 video with pose tracking and movement overlays.")

            if "annotated_video" in st.session_state:
                st.download_button(
                    "Download Video",
                    data=st.session_state["annotated_video"],
                    file_name="annotated_shot.mp4",
                    mime="video/mp4",
                    width="stretch"
                )

    with export2:
        with st.container(border=True):
            st.markdown("### PDF Report")
            st.caption("Detailed analysis, statistics and visualizations.")

            if "analysis_pdf" in st.session_state:
                st.download_button(
                    "Download PDF",
                    data=st.session_state["analysis_pdf"],
                    file_name="Basketball_Shot_Analysis_Report.pdf",
                    mime="application/pdf",
                    width="stretch"
                )

    with export3:
        with st.container(border=True):
            st.markdown("### CSV Data")
            st.caption("Frame-by-frame measurements and tracking results.")

            st.download_button(
                "Download CSV",
                data=st.session_state["analysis_csv"],
                file_name="basketball_analysis.csv",
                mime="text/csv",
                width="stretch"
            )

else:
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B40, #203B55);
        border: 1px solid #34516C;
        border-left: 5px solid #F28C28;
        border-radius: 16px;
        padding: 30px;
        margin-top: 25px;
        margin-bottom: 25px;
    ">
        <h2 style="color:#FFFFFF; margin-bottom:10px;">
            Welcome to Basketball Shot Analyzer
        </h2>
        <p style="color:#C2D2E2; font-size:16px;">
            Analyze basketball shooting movements using computer vision,
            pose estimation and temporal motion analysis.
            Upload your video in the sidebar to get started.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Explore the Features")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.markdown("""
        <div style="background:#172B40; border:1px solid #29435E;
        border-radius:14px; padding:22px; min-height:190px;">
            <div style="font-size:30px;">&#127919;</div>
            <h3 style="color:#FF9F43;">AI Pose Detection</h3>
            <p style="color:#B8C9DA;">
                Detect body landmarks and track shooting arm movement
                using MediaPipe.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with feature2:
        st.markdown("""
        <div style="background:#172B40; border:1px solid #29435E;
        border-radius:14px; padding:22px; min-height:190px;">
            <div style="font-size:30px;">&#128200;</div>
            <h3 style="color:#FF9F43;">Motion Analytics</h3>
            <p style="color:#B8C9DA;">
                Analyze elbow angles, angular velocity and
                movement patterns over time.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with feature3:
        st.markdown("""
        <div style="background:#172B40; border:1px solid #29435E;
        border-radius:14px; padding:22px; min-height:190px;">
            <div style="font-size:30px;">&#128196;</div>
            <h3 style="color:#FF9F43;">Detailed Reports</h3>
            <p style="color:#B8C9DA;">
                Generate annotated videos, downloadable CSV data
                and PDF analysis reports.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <p style="color:#8298AE; text-align:center; margin-top:45px;">
        COMPUTER VISION &nbsp; | &nbsp; MEDIA PIPE &nbsp; | &nbsp;
        PYTHON &nbsp; | &nbsp; STREAMLIT
    </p>
    """, unsafe_allow_html=True)










