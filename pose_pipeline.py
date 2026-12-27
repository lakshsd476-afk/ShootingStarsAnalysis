import csv
import cv2
import mediapipe as mp
import numpy as np
from angle_calculation import calculate_angle
from temporal_analysis import TemporalShotAnalyzer


# ------------------------------------------------------------


def analyze_video(video_path, output_csv):
    # MediaPipe configuration
    # ------------------------------------------------------------

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path="pose_landmarker_full.task"
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1
    )


    # ------------------------------------------------------------
    # Open basketball video
    # ------------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Could not open video!")
        raise RuntimeError

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    frame_index = 0
    last_timestamp_ms = -1

    temporal_analyzer = TemporalShotAnalyzer(window_size=5)
    analysis_data = []


    # ------------------------------------------------------------
    # MediaPipe landmark IDs:
    # Right shoulder/elbow/wrist: 12, 14, 16
    # Left shoulder/elbow/wrist:  11, 13, 15

    arms = [
        ("Right", 12, 14, 16),
        ("Left", 11, 13, 15)
    ]


    # ------------------------------------------------------------
    # CSV row template
    # ------------------------------------------------------------


    def empty_frame_record(frame_number, time_ms, status):
        """Create a CSV record with missing measurements."""

        return {
            "frame": frame_number,
            "timestamp_ms": time_ms,
            "elbow_angle": None,
            "elbow_angle_3d": None,
            "elbow_angle_difference": None,
            "tracking_status_3d": "Unavailable",
            "smoothed_angle": None,
            "angular_velocity": None,
            "phase": "Unknown",
            "shoulder_visibility": None,
            "elbow_visibility": None,
            "wrist_visibility": None,
            "shoulder_x": None,
            "shoulder_y": None,
            "elbow_x": None,
            "elbow_y": None,
            "wrist_x": None,
            "wrist_y": None,
            "tracking_status": status,
            "invalid_reason": status,
            "elbow_angle_3d_validated": None,

            "shoulder_visibility_3d": None,
            "elbow_visibility_3d": None,
            "wrist_visibility_3d": None,

            "shoulder_presence_3d": None,
            "elbow_presence_3d": None,
            "wrist_presence_3d": None,
        }



    try:
        with PoseLandmarker.create_from_options(options) as landmarker:

            while cap.isOpened():

                ret, frame = cap.read()

                if not ret:
                    print("Video finished or frame could not be read.")
                    break

                height, width = frame.shape[:2]

                # Convert BGR frame to RGB for MediaPipe.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Generate strictly increasing timestamps.
                timestamp_ms = int(frame_index * 1000 / fps)
                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp_ms + 1
                )
                last_timestamp_ms = timestamp_ms

                # Detect pose.
                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # One CSV row is created for every processed video frame.
                right_frame_data = empty_frame_record(
                    frame_index,
                    timestamp_ms,
                    "No person detected"
                )

                if result.pose_landmarks:

                    landmarks = result.pose_landmarks[0]

                    # --------------------------------------------------------
                    # 3D RIGHT ELBOW ANGLE WITH CONFIDENCE VALIDATION
                    # --------------------------------------------------------

                    world_angle = None
                    world_angle_validated = None

                    world_tracking_status = "Unavailable"

                    world_shoulder_visibility = None
                    world_elbow_visibility = None
                    world_wrist_visibility = None

                    world_shoulder_presence = None
                    world_elbow_presence = None
                    world_wrist_presence = None

                    confidence_threshold = 0.5

                    if result.pose_world_landmarks:

                        world_landmarks = result.pose_world_landmarks[0]

                        world_shoulder = world_landmarks[12]
                        world_elbow = world_landmarks[14]
                        world_wrist = world_landmarks[16]

                        # Extract 3D visibility confidence.
                        world_shoulder_visibility = getattr(
                            world_shoulder, "visibility", None
                        )

                        world_elbow_visibility = getattr(
                            world_elbow, "visibility", None
                        )

                        world_wrist_visibility = getattr(
                            world_wrist, "visibility", None
                        )

                        # Extract 3D presence confidence.
                        world_shoulder_presence = getattr(
                            world_shoulder, "presence", None
                        )

                        world_elbow_presence = getattr(
                            world_elbow, "presence", None
                        )

                        world_wrist_presence = getattr(
                            world_wrist, "presence", None
                        )

                        # Store confidence values as floats.
                        confidence_values = [
                            world_shoulder_visibility,
                            world_elbow_visibility,
                            world_wrist_visibility,
                            world_shoulder_presence,
                            world_elbow_presence,
                            world_wrist_presence
                        ]

                        confidence_values = [
                            float(value) if value is not None else None
                            for value in confidence_values
                        ]

                        (
                            world_shoulder_visibility,
                            world_elbow_visibility,
                            world_wrist_visibility,
                            world_shoulder_presence,
                            world_elbow_presence,
                            world_wrist_presence
                        ) = confidence_values

                        # Check whether 3D coordinates are finite.
                        world_coordinates = [
                            world_shoulder.x,
                            world_shoulder.y,
                            world_shoulder.z,
                            world_elbow.x,
                            world_elbow.y,
                            world_elbow.z,
                            world_wrist.x,
                            world_wrist.y,
                            world_wrist.z
                        ]

                        coordinates_valid = all(
                            np.isfinite(value)
                            for value in world_coordinates
                        )

                        # Calculate raw 3D angle if coordinates are usable.
                        if coordinates_valid:

                            world_angle = calculate_angle(
                                (
                                    world_shoulder.x,
                                    world_shoulder.y,
                                    world_shoulder.z
                                ),
                                (
                                    world_elbow.x,
                                    world_elbow.y,
                                    world_elbow.z
                                ),
                                (
                                    world_wrist.x,
                                    world_wrist.y,
                                    world_wrist.z
                                )
                            )

                            if world_angle is None:
                                world_tracking_status = "Invalid geometry"

                            else:

                                # All six confidence values must be available,
                                # finite and above the experimental threshold.
                                confidence_valid = all(
                                    value is not None
                                    and np.isfinite(value)
                                    and value >= confidence_threshold
                                    for value in confidence_values
                                )

                                if confidence_valid:

                                    world_angle_validated = world_angle

                                    world_tracking_status = "Valid"

                                else:

                                    world_tracking_status = "Low confidence"

                        else:

                            world_tracking_status = "Non-finite coordinates"


                    # Store raw angle, validated angle and confidence values.
                    right_frame_data.update({

                        "elbow_angle_3d": (
                            round(world_angle, 2)
                            if world_angle is not None else None
                        ),

                        "elbow_angle_3d_validated": (
                            round(world_angle_validated, 2)
                            if world_angle_validated is not None else None
                        ),

                        "tracking_status_3d": world_tracking_status,

                        "shoulder_visibility_3d": (
                            round(world_shoulder_visibility, 3)
                            if world_shoulder_visibility is not None else None
                        ),

                        "elbow_visibility_3d": (
                            round(world_elbow_visibility, 3)
                            if world_elbow_visibility is not None else None
                        ),

                        "wrist_visibility_3d": (
                            round(world_wrist_visibility, 3)
                            if world_wrist_visibility is not None else None
                        ),

                        "shoulder_presence_3d": (
                            round(world_shoulder_presence, 3)
                            if world_shoulder_presence is not None else None
                        ),

                        "elbow_presence_3d": (
                            round(world_elbow_presence, 3)
                            if world_elbow_presence is not None else None
                        ),

                        "wrist_presence_3d": (
                            round(world_wrist_presence, 3)
                            if world_wrist_presence is not None else None
                        )
                    })

                    # Convert normalized landmarks into pixel coordinates.
                    pixel_landmarks = [
                        (
                            int(lm.x * width),
                            int(lm.y * height)
                        )
                        for lm in landmarks
                    ]

                    # Default status changes if the right arm is processed.
                    right_frame_data["tracking_status"] = "Invalid"

                    for arm_name, shoulder_id, elbow_id, wrist_id in arms:

                        # Original normalized MediaPipe landmarks.
                        shoulder = landmarks[shoulder_id]
                        elbow = landmarks[elbow_id]
                        wrist = landmarks[wrist_id]

                        # Pixel coordinates used for angle calculation/drawing.
                        shoulder_point = pixel_landmarks[shoulder_id]
                        elbow_point = pixel_landmarks[elbow_id]
                        wrist_point = pixel_landmarks[wrist_id]

                        # Visibility values.
                        shoulder_visibility = float(shoulder.visibility)
                        elbow_visibility = float(elbow.visibility)
                        wrist_visibility = float(wrist.visibility)

                        minimum_visibility = min(
                            shoulder_visibility,
                            elbow_visibility,
                            wrist_visibility
                        )

                        # Segment lengths in pixels.
                        upper_arm_length = (
                            (shoulder_point[0] - elbow_point[0]) ** 2
                            + (shoulder_point[1] - elbow_point[1]) ** 2
                        ) ** 0.5

                        forearm_length = (
                            (elbow_point[0] - wrist_point[0]) ** 2
                            + (elbow_point[1] - wrist_point[1]) ** 2
                        ) ** 0.5

                        # Tracking-quality checks.
                        coordinates = [
                            shoulder.x, shoulder.y,
                            elbow.x, elbow.y,
                            wrist.x, wrist.y
                        ]

                        if not all(np.isfinite(value) for value in coordinates):
                            invalid_reason = "Non-finite coordinates"

                        elif not all(
                            0.0 <= value <= 1.0
                            for value in [
                                shoulder.x, shoulder.y,
                                elbow.x, elbow.y,
                                wrist.x, wrist.y
                            ]
                        ):
                            invalid_reason = "Landmark outside frame"

                        elif minimum_visibility < 0.5:
                            invalid_reason = "Low landmark visibility"

                        elif upper_arm_length < 20:
                            invalid_reason = "Upper arm too short"

                        elif forearm_length < 20:
                            invalid_reason = "Forearm too short"

                        else:
                            invalid_reason = None

                        valid_tracking = invalid_reason is None

                        angle = None

                        if valid_tracking:
                            angle = calculate_angle(
                                shoulder_point,
                                elbow_point,
                                wrist_point
                            )

                        # Populate right-arm diagnostic fields even when
                        # the measurement is rejected. This helps us inspect
                        # why a frame was considered unreliable.
                        if arm_name == "Right":
                            right_frame_data.update({
                                "elbow_angle_difference": (
                                    round(abs(angle - world_angle_validated), 2)
                                    if angle is not None and world_angle_validated is not None
                                    else None
                                ),
                                "invalid_reason": invalid_reason,
                                "shoulder_visibility": round(
                                    shoulder_visibility, 3
                                ),
                                "elbow_visibility": round(
                                    elbow_visibility, 3
                                ),
                                "wrist_visibility": round(
                                    wrist_visibility, 3
                                ),
                                "shoulder_x": round(shoulder.x, 4),
                                "shoulder_y": round(shoulder.y, 4),
                                "elbow_x": round(elbow.x, 4),
                                "elbow_y": round(elbow.y, 4),
                                "wrist_x": round(wrist.x, 4),
                                "wrist_y": round(wrist.y, 4)
                            })

                        if angle is not None:

                            # Draw arm connections.
                            cv2.line(
                                frame,
                                shoulder_point,
                                elbow_point,
                                (0, 255, 0),
                                3
                            )

                            cv2.line(
                                frame,
                                elbow_point,
                                wrist_point,
                                (0, 255, 0),
                                3
                            )

                            # Draw joints.
                            for point in (
                                shoulder_point,
                                elbow_point,
                                wrist_point
                            ):
                                cv2.circle(
                                    frame,
                                    point,
                                    7,
                                    (0, 0, 255),
                                    -1
                                )

                            # Display elbow angle.
                            y_position = (
                                50 if arm_name == "Right" else 90
                            )

                            cv2.putText(
                                frame,
                                f"{arm_name} Elbow: {angle:.1f} deg",
                                (30, y_position),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2
                            )

                            if arm_name == "Right":

                                # Update temporal analysis only with
                                # measurements that passed tracking checks.
                                temporal_result = temporal_analyzer.update(
                                    angle,
                                    timestamp_ms
                                )

                                phase = temporal_result["phase"]
                                angular_velocity = temporal_result[
                                    "angular_velocity"
                                ]
                                smoothed_angle = temporal_result[
                                    "smoothed_angle"
                                ]

                                right_frame_data.update({
                                    "elbow_angle": round(angle, 2),
                                    "smoothed_angle": smoothed_angle,
                                    "angular_velocity": angular_velocity,
                                    "phase": phase,
                                    "tracking_status": "Valid"
                                })

                                cv2.putText(
                                    frame,
                                    f"Estimated Phase: {phase}",
                                    (30, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.75,
                                    (255, 200, 0),
                                    2
                                )

                                if angular_velocity is not None:
                                    cv2.putText(
                                        frame,
                                        (
                                            "Angular Velocity: "
                                            f"{angular_velocity:.1f} deg/s"
                                        ),
                                        (30, 180),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.65,
                                        (255, 255, 0),
                                        2
                                    )

                                if smoothed_angle is not None:
                                    cv2.putText(
                                        frame,
                                        (
                                            "Smoothed Angle: "
                                            f"{smoothed_angle:.1f} deg"
                                        ),
                                        (30, 215),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.65,
                                        (255, 255, 0),
                                        2
                                    )

                        else:
                            # Show tracking warning.
                            cv2.putText(
                                frame,
                                f"{arm_name} arm tracking unreliable",
                                (
                                    30,
                                    260 if arm_name == "Right" else 300
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 255),
                                2
                            )

                            if arm_name == "Right":
                                # Clear history so velocity/smoothing does
                                # not bridge across an invalid tracking gap.
                                temporal_analyzer.reset()

                                right_frame_data["tracking_status"] = "Invalid"

                    # Append exactly one right-arm record per detected-person frame.
                    analysis_data.append(right_frame_data)

                else:
                    # No pose detected: record the frame and reset temporal history.
                    temporal_analyzer.reset()

                    analysis_data.append(
                        empty_frame_record(
                            frame_index,
                            timestamp_ms,
                            "No person detected"
                        )
                    )

                    cv2.putText(
                        frame,
                        "No person detected",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )


                frame_index += 1

    finally:
        cap.release()

        # --------------------------------------------------------
        # Export analysis results
        # --------------------------------------------------------

    fieldnames = [
        "frame",
        "timestamp_ms",

        # 2D analysis
        "elbow_angle",

        # 3D analysis
        "elbow_angle_3d",
        "elbow_angle_3d_validated",
        "elbow_angle_difference",
        "tracking_status_3d",

        # 3D confidence
        "shoulder_visibility_3d",
        "elbow_visibility_3d",
        "wrist_visibility_3d",

        "shoulder_presence_3d",
        "elbow_presence_3d",
        "wrist_presence_3d",

        # Temporal analysis
        "smoothed_angle",
        "angular_velocity",
        "phase",

        # 2D visibility
        "shoulder_visibility",
        "elbow_visibility",
        "wrist_visibility",

        # 2D coordinates
        "shoulder_x",
        "shoulder_y",
        "elbow_x",
        "elbow_y",
        "wrist_x",
        "wrist_y",

        # Tracking diagnostics
        "tracking_status",
        "invalid_reason"
    ]

    with open(
        str(output_csv),
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(analysis_data)

    print("CSV report saved successfully!")
    print(f"Frames recorded: {len(analysis_data)}")

    print("Basketball analysis completed!")
    return str(output_csv)
