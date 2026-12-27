
from collections import deque
import numpy as np


class TemporalShotAnalyzer:

    def __init__(
        self,
        window_size=5,
        smoothing_alpha=0.35,
        max_gap_ms=150,
        velocity_threshold=25
    ):
        self.angle_history = deque(maxlen=window_size)

        self.alpha = smoothing_alpha
        self.max_gap_ms = max_gap_ms
        self.velocity_threshold = velocity_threshold

        self.previous_smoothed_angle = None
        self.previous_timestamp = None

    def reset(self):
        """Reset temporal history after unreliable tracking."""

        self.angle_history.clear()

        self.previous_smoothed_angle = None
        self.previous_timestamp = None

    def update(self, elbow_angle, timestamp_ms):

        # Validate input.
        try:
            angle = float(elbow_angle)
            timestamp = float(timestamp_ms)

        except (TypeError, ValueError):
            self.reset()
            return self._unknown_result()

        if not np.isfinite(angle) or not np.isfinite(timestamp):
            self.reset()
            return self._unknown_result()

        if not 0 <= angle <= 180:
            self.reset()
            return self._unknown_result()

        # Check timestamp continuity.
        if self.previous_timestamp is not None:

            elapsed = timestamp - self.previous_timestamp

            if elapsed <= 0:
                self.reset()
                return self._unknown_result()

            if elapsed > self.max_gap_ms:
                self.reset()

        # Store the new measurement.
        self.angle_history.append(angle)

        # Median filtering.
        median_angle = float(
            np.median(self.angle_history)
        )

        # Exponential smoothing.
        if self.previous_smoothed_angle is None:

            smoothed_angle = median_angle

        else:

            smoothed_angle = (
                self.alpha * median_angle
                + (1 - self.alpha) * self.previous_smoothed_angle
            )

        # Calculate angular velocity.
        angular_velocity = None

        if self.previous_smoothed_angle is not None:

            elapsed_seconds = (
                timestamp - self.previous_timestamp
            ) / 1000.0

            if elapsed_seconds > 0:

                angular_velocity = (
                    smoothed_angle - self.previous_smoothed_angle
                ) / elapsed_seconds

        # Classify arm movement.
        movement = self.detect_movement(angular_velocity)

        # Update temporal reference values.
        self.previous_smoothed_angle = smoothed_angle
        self.previous_timestamp = timestamp

        return {
            "phase": movement,
            "angular_velocity": (
                round(angular_velocity, 2)
                if angular_velocity is not None
                else None
            ),
            "smoothed_angle": round(smoothed_angle, 2)
        }

    def detect_movement(self, velocity):

        if velocity is None:
            return "Initializing"

        if velocity > self.velocity_threshold:
            return "Arm Extension"

        if velocity < -self.velocity_threshold:
            return "Arm Flexion"

        return "Stable / Transition"

    @staticmethod
    def _unknown_result():

        return {
            "phase": "Unknown",
            "angular_velocity": None,
            "smoothed_angle": None
        }
