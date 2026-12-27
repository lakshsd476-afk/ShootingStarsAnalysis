
import cv2
import csv
import os
import math
from pathlib import Path


def create_annotated_video(video_path, csv_path, output_path):
    # --------------------------------------------------
    # FILE PATHS
    # --------------------------------------------------

    VIDEO_PATH = str(video_path)
    CSV_PATH = str(csv_path)
    OUTPUT_DIR = str(Path(output_path).parent)
    OUTPUT_PATH = str(output_path)

    os.makedirs(OUTPUT_DIR, exist_ok=True)


    # --------------------------------------------------
    # LOAD CSV ANALYSIS
    # --------------------------------------------------

    analysis_data = {}

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            analysis_data[int(row["frame"])] = row

    print("CSV data loaded:", len(analysis_data), "frames")


    # --------------------------------------------------
    # OPEN ORIGINAL VIDEO
    # --------------------------------------------------

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise SystemExit("Error: Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise SystemExit("Error: Could not create output video.")

    print("Input video:", width, "x", height)
    print("FPS:", fps)
    print("Total frames:", total_frames)


    # --------------------------------------------------
    # HELPER FUNCTION
    # --------------------------------------------------

    def get_number(row, key):
        try:
            value = float(row.get(key, ""))
            if math.isfinite(value):
                return value
        except (ValueError, TypeError):
            pass

        return None


    def draw_text(frame, text, position, color=(255, 255, 255)):
        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
            cv2.LINE_AA
        )


    # --------------------------------------------------
    # PROCESS VIDEO FRAME BY FRAME
    # --------------------------------------------------

    frame_index = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        row = analysis_data.get(frame_index)

        # Background information panel
        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (15, 15),
            (650, 235),
            (0, 0, 0),
            -1
        )

        frame = cv2.addWeighted(
            overlay,
            0.60,
            frame,
            0.40,
            0
        )

        draw_text(
            frame,
            "BASKETBALL SHOT ANALYZER",
            (30, 50),
            (0, 255, 255)
        )

        draw_text(
            frame,
            f"Frame: {frame_index}",
            (30, 85)
        )

        if row is not None:

            # Read measurements
            angle = get_number(row, "elbow_angle")
            smoothed = get_number(row, "smoothed_angle")
            velocity = get_number(row, "angular_velocity")

            phase = row.get("phase", "Unknown")
            status = row.get("tracking_status", "Unknown")

            # Read normalized joint coordinates
            shoulder_x = get_number(row, "shoulder_x")
            shoulder_y = get_number(row, "shoulder_y")

            elbow_x = get_number(row, "elbow_x")
            elbow_y = get_number(row, "elbow_y")

            wrist_x = get_number(row, "wrist_x")
            wrist_y = get_number(row, "wrist_y")

            coordinates = [
                shoulder_x, shoulder_y,
                elbow_x, elbow_y,
                wrist_x, wrist_y
            ]

            coordinates_available = all(
                value is not None
                for value in coordinates
            )

            coordinates_inside_frame = (
                coordinates_available
                and all(0 <= value <= 1 for value in coordinates)
            )

            # Draw right arm
            if coordinates_inside_frame:

                shoulder = (
                    int(shoulder_x * width),
                    int(shoulder_y * height)
                )

                elbow = (
                    int(elbow_x * width),
                    int(elbow_y * height)
                )

                wrist = (
                    int(wrist_x * width),
                    int(wrist_y * height)
                )

                arm_color = (
                    (0, 255, 0)
                    if status == "Valid"
                    else (0, 165, 255)
                )

                cv2.line(
                    frame,
                    shoulder,
                    elbow,
                    arm_color,
                    4
                )

                cv2.line(
                    frame,
                    elbow,
                    wrist,
                    arm_color,
                    4
                )

                for point in (shoulder, elbow, wrist):
                    cv2.circle(
                        frame,
                        point,
                        9,
                        (0, 0, 255),
                        -1
                    )

            # Display measurements
            draw_text(
                frame,
                f"Elbow Angle: {angle:.1f} deg"
                if angle is not None
                else "Elbow Angle: Unavailable",
                (30, 125),
                (0, 255, 0)
            )

            draw_text(
                frame,
                f"Smoothed Angle: {smoothed:.1f} deg"
                if smoothed is not None
                else "Smoothed Angle: Unavailable",
                (30, 165)
            )

            draw_text(
                frame,
                f"Phase: {phase}",
                (30, 205),
                (255, 200, 0)
            )

            draw_text(
                frame,
                f"Tracking: {status}",
                (30, 275),
                (0, 255, 0) if status == "Valid"
                else (0, 165, 255)
            )

            if velocity is not None:
                draw_text(
                    frame,
                    f"Angular Velocity: {velocity:.1f} deg/s",
                    (30, 315)
                )

        else:

            draw_text(
                frame,
                "No CSV analysis available",
                (30, 125),
                (0, 0, 255)
            )

        # Save annotated frame
        writer.write(frame)

        frame_index += 1

        if frame_index % 50 == 0:
            print(
                f"Processed {frame_index}/{total_frames} frames"
            )


    # --------------------------------------------------
    # CLEANUP
    # --------------------------------------------------

    cap.release()
    writer.release()

    print("\n================================")
    print("ANNOTATED VIDEO CREATED!")
    print("Output:", OUTPUT_PATH)
    print("Frames processed:", frame_index)
    print("================================")

