import csv
import math
import statistics
from collections import Counter
from pathlib import Path
from io import BytesIO

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)


def get_number(row, column):
    try:
        value = float(row.get(column, ""))
        if math.isfinite(value):
            return value
    except (ValueError, TypeError):
        pass

    return None


def get_statistics(values):
    if not values:
        return None

    return {
        "average": statistics.mean(values),
        "minimum": min(values),
        "maximum": max(values),
        "std_dev": statistics.stdev(values) if len(values) > 1 else 0
    }


def format_value(value, suffix=""):
    if value is None:
        return "Not available"

    return f"{value:.2f}{suffix}"


def create_graph(data, column, title, y_label):
    timestamps = []
    values = []

    for row in data:
        value = get_number(row, column)
        timestamp = get_number(row, "timestamp_ms")

        if value is not None:
            timestamps.append(
                timestamp if timestamp is not None else len(timestamps)
            )
            values.append(value)

    if not values:
        return None

    buffer = BytesIO()

    figure, axis = plt.subplots(figsize=(9, 3.5))
    axis.plot(timestamps, values, linewidth=1.5)
    axis.set_title(title)
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(buffer, format="png", dpi=150)
    plt.close(figure)

    buffer.seek(0)
    return buffer


def generate_report(csv_path, video_path, output_pdf):

    csv_path = Path(csv_path)
    video_path = Path(video_path)
    output_pdf = Path(output_pdf)

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    # Load analysis data
    with open(csv_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        data = list(reader)

    if not data:
        raise ValueError("The analysis CSV contains no data.")

    # Read video information
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open the input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = total_frames / fps if fps > 0 else 0

    cap.release()

    # Extract measurements
    angles = [
        get_number(row, "elbow_angle")
        for row in data
    ]
    angles = [value for value in angles if value is not None]

    smoothed_angles = [
        get_number(row, "smoothed_angle")
        for row in data
    ]
    smoothed_angles = [
        value for value in smoothed_angles if value is not None
    ]

    velocities = [
        get_number(row, "angular_velocity")
        for row in data
    ]
    velocities = [
        value for value in velocities if value is not None
    ]

    angle_stats = get_statistics(angles)
    velocity_stats = get_statistics(velocities)

    # Tracking and movement labels
    tracking_counts = Counter(
        row.get("tracking_status", "Unknown") or "Unknown"
        for row in data
    )

    phase_counts = Counter(
        row.get("phase", "Unknown") or "Unknown"
        for row in data
    )

    valid_frames = tracking_counts.get("Valid", 0)
    other_frames = len(data) - valid_frames

    valid_percentage = valid_frames / len(data) * 100
    other_percentage = other_frames / len(data) * 100

    # PDF document
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=22,
            leading=28,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=15
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=15,
            spaceAfter=8
        )
    )

    story = []

    def add_table(rows, widths):
        table = Table(rows, colWidths=widths)
        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
            ])
        )
        story.append(table)
        story.append(Spacer(1, 10))

    # Title
    story.append(
        Paragraph("BASKETBALL SHOT ANALYSIS", styles["ReportTitle"])
    )

    story.append(
        Paragraph(
            "Computer Vision Based Shooting Movement Analysis",
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "This report presents an analysis of basketball shooting "
            "movement using video-based pose estimation, elbow-angle "
            "calculations, and temporal measurements.",
            styles["BodyText"]
        )
    )

    # Video overview
    story.append(
        Paragraph("1. Video Overview", styles["SectionHeading"])
    )

    add_table(
        [
            ["Parameter", "Value"],
            ["Input video", video_path.name],
            ["Resolution", f"{width} x {height}"],
            ["Frame rate", f"{fps:.2f} FPS"],
            ["Total video frames", str(total_frames)],
            ["Duration", f"{duration:.2f} seconds"],
            ["Analyzed CSV records", str(len(data))]
        ],
        [210, 260]
    )

    # Elbow angle analysis
    story.append(
        Paragraph("2. Elbow Angle Analysis", styles["SectionHeading"])
    )

    add_table(
        [
            ["Measurement", "Value"],
            ["Available angle measurements", str(len(angles))],
            ["Average angle", format_value(
                angle_stats["average"] if angle_stats else None,
                " degrees"
            )],
            ["Minimum angle", format_value(
                angle_stats["minimum"] if angle_stats else None,
                " degrees"
            )],
            ["Maximum angle", format_value(
                angle_stats["maximum"] if angle_stats else None,
                " degrees"
            )],
            ["Standard deviation", format_value(
                angle_stats["std_dev"] if angle_stats else None,
                " degrees"
            )],
            ["Smoothed angle measurements", str(len(smoothed_angles))]
        ],
        [210, 260]
    )

    # Angular velocity
    story.append(
        Paragraph("3. Angular Velocity Analysis", styles["SectionHeading"])
    )

    add_table(
        [
            ["Measurement", "Value"],
            ["Available measurements", str(len(velocities))],
            ["Average angular velocity", format_value(
                velocity_stats["average"] if velocity_stats else None,
                " degrees/second"
            )],
            ["Minimum angular velocity", format_value(
                velocity_stats["minimum"] if velocity_stats else None,
                " degrees/second"
            )],
            ["Maximum angular velocity", format_value(
                velocity_stats["maximum"] if velocity_stats else None,
                " degrees/second"
            )]
        ],
        [210, 260]
    )

    # Tracking summary
    story.append(
        Paragraph("4. Pose Tracking Summary", styles["SectionHeading"])
    )

    add_table(
        [
            ["Tracking Status", "Frames", "Percentage"],
            ["Valid", str(valid_frames), f"{valid_percentage:.2f}%"],
            ["Invalid / Other", str(other_frames), f"{other_percentage:.2f}%"]
        ],
        [170, 140, 160]
    )

    # Movement distribution
    story.append(
        Paragraph("5. Movement Phase Distribution", styles["SectionHeading"])
    )

    phase_table = [["Movement Label", "Frames", "Percentage"]]

    for phase, count in phase_counts.most_common():
        percentage = count / len(data) * 100
        phase_table.append([
            str(phase),
            str(count),
            f"{percentage:.2f}%"
        ])

    add_table(phase_table, [210, 130, 130])

    # Graphs
    story.append(PageBreak())

    story.append(
        Paragraph("6. Analysis Visualizations", styles["SectionHeading"])
    )

    angle_graph = create_graph(
        data,
        "elbow_angle",
        "Elbow Angle Over Time",
        "Elbow Angle (degrees)"
    )

    velocity_graph = create_graph(
        data,
        "angular_velocity",
        "Angular Velocity Over Time",
        "Angular Velocity (degrees/second)"
    )

    for graph, caption in [
        (angle_graph, "Figure 1. Elbow Angle Analysis"),
        (velocity_graph, "Figure 2. Angular Velocity Analysis")
    ]:
        if graph is not None:
            story.append(
                Image(graph, width=6.5 * inch, height=2.7 * inch)
            )
            story.append(Paragraph(caption, styles["Italic"]))
            story.append(Spacer(1, 15))
        else:
            story.append(
                Paragraph(
                    f"{caption}: No valid measurements available.",
                    styles["BodyText"]
                )
            )

    # Limitations
    story.append(
        Paragraph("7. Limitations", styles["SectionHeading"])
    )

    limitations = [
        "Pose landmarks and joint angles are estimates produced by a "
        "computer vision model.",
        "The video viewpoint can affect landmark visibility and angle "
        "projection.",
        "The 2D elbow angle represents geometry in the image plane and "
        "is not necessarily the anatomical 3D elbow angle.",
        "Movement labels are algorithmic estimates and have not been "
        "independently validated against expert annotations.",
        "Tracking validity indicates whether selected measurements passed "
        "the implemented checks. It does not guarantee anatomical accuracy."
    ]

    for item in limitations:
        story.append(Paragraph("- " + item, styles["BodyText"]))
        story.append(Spacer(1, 6))

    # Conclusion
    story.append(
        Paragraph("8. Conclusion", styles["SectionHeading"])
    )

    story.append(
        Paragraph(
            "The system processes basketball shooting footage using pose "
            "estimation and temporal measurements. It produces elbow-angle "
            "data, angular-velocity measurements, movement labels, "
            "visualizations, and an annotated output video. The results "
            "provide a preliminary computer-vision-based description of "
            "shooting movement rather than a biomechanically validated "
            "assessment.",
            styles["BodyText"]
        )
    )

    # Generate PDF
    doc.build(story)

    print("PDF report generated successfully!")
    print("Location:", output_pdf)

    return output_pdf
