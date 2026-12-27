
import numpy as np

def calculate_angle(a, b, c):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    if denominator == 0:
        return None

    cosine_angle = np.dot(ba, bc) / denominator
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))

    return angle


if __name__ == "__main__":
    shoulder = [100, 100]
    elbow = [150, 150]
    wrist = [200, 100]

    print(
        "Elbow angle:",
        round(calculate_angle(shoulder, elbow, wrist), 2)
    )
