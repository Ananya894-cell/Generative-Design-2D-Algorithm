import cv2
import numpy as np


def compute_marker_edge_centers(corners):
    """
    OpenCV ArUco corner order:

        0 -------- 1
        |          |
        |          |
        3 -------- 2

    Returns:
        top, right, bottom, left, center
    """

    c0, c1, c2, c3 = corners.astype(np.float32)

    top = (c0 + c1) / 2
    right = (c1 + c2) / 2
    bottom = (c2 + c3) / 2
    left = (c3 + c0) / 2
    center = (c0 + c1 + c2 + c3) / 4

    return {
        "top": top,
        "right": right,
        "bottom": bottom,
        "left": left,
        "center": center
    }
    import cv2


def draw_edge_centers(image, markers):
    """
    Draws edge centers for debugging.
    """

    output = image.copy()

    colors = {
        "top": (255, 0, 0),
        "right": (0, 255, 0),
        "bottom": (0, 0, 255),
        "left": (255, 255, 0),
        "center": (0, 255, 255)
    }

    for marker_id, marker in markers.items():

        edges = compute_marker_edge_centers(marker["corners"])

        for name, pt in edges.items():

            x, y = map(int, pt)

            cv2.circle(
                output,
                (x, y),
                6,
                colors[name],
                -1
            )

            cv2.putText(
                output,
                name[0].upper(),
                (x + 8, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colors[name],
                1
            )

    return output