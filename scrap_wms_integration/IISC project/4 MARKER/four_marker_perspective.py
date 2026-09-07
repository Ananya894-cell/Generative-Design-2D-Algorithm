import cv2
import numpy as np
from config import *


# ==========================================
# LOAD ARUCO DICTIONARY
# ==========================================

ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
}

dictionary = cv2.aruco.getPredefinedDictionary(
    ARUCO_DICT_MAP[ARUCO_DICT]
)

parameters = cv2.aruco.DetectorParameters()

detector = cv2.aruco.ArucoDetector(
    dictionary,
    parameters
)


# ==========================================
# DETECT MARKERS
# ==========================================

def detect_markers(image):

    debug = image.copy()

    corners, ids, rejected = detector.detectMarkers(image)

    markers = {}

    if ids is None:
        return debug, markers

    ids = ids.flatten()

    for marker_corners, marker_id in zip(corners, ids):

        pts = marker_corners.reshape((4, 2))

        pts = pts.astype(int)

        top_left, top_right, bottom_right, bottom_left = pts

        center_x = int(np.mean(pts[:, 0]))
        center_y = int(np.mean(pts[:, 1]))

        markers[int(marker_id)] = {
          "corners": pts,
          "center": (center_x, center_y)
        }

        # Green outline
        cv2.polylines(
            debug,
            [pts],
            True,
            (0, 255, 0),
            2
        )

        # Red center
        cv2.circle(
            debug,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        # Marker ID
        cv2.putText(
            debug,
            f"ID {marker_id}",
            (top_left[0], top_left[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    required_ids = [0, 1, 2, 3]

    for marker_id in required_ids:
      if marker_id not in markers:
         raise ValueError(
             f"Required marker ID {marker_id} not detected."
        )

    return debug, markers

# ==========================================
# GET WORKSPACE CORNERS
# ==========================================

import numpy as np

def get_workspace_corners(markers):
    """
    Returns the four INNER corners of the workspace.

    OpenCV corner order:
        0 = Top Left
        1 = Top Right
        2 = Bottom Right
        3 = Bottom Left
    """

    workspace = np.float32([
        markers[0]["corners"][2],   # BR of top-left marker
        markers[1]["corners"][3],   # BL of top-right marker
        markers[2]["corners"][0],   # TL of bottom-right marker
        markers[3]["corners"][1]    # TR of bottom-left marker
    ])

    return workspace
    
    # ==========================================
# PERSPECTIVE CORRECTION
# ==========================================

import cv2
import numpy as np

def correct_perspective(image, markers):

    src_pts = get_workspace_corners(markers)

    # -----------------------------
    # Calculate dynamic output size
    # -----------------------------

    width_top = np.linalg.norm(src_pts[1] - src_pts[0])
    width_bottom = np.linalg.norm(src_pts[2] - src_pts[3])

    height_left = np.linalg.norm(src_pts[3] - src_pts[0])
    height_right = np.linalg.norm(src_pts[2] - src_pts[1])

    output_width = int(max(width_top, width_bottom))
    output_height = int(max(height_left, height_right))

    print(f"Workspace size: {output_width} x {output_height}")

    dst_pts = np.float32([
        [0, 0],
        [output_width - 1, 0],
        [output_width - 1, output_height - 1],
        [0, output_height - 1]
    ])

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(
        image,
        H,
        (output_width, output_height)
    )

    return warped

    src_pts = get_workspace_corners(markers)

    dst_pts = np.float32([
        [0, 0],
        [OUTPUT_WIDTH, 0],
        [OUTPUT_WIDTH, OUTPUT_HEIGHT],
        [0, OUTPUT_HEIGHT]
    ])

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(
        image,
        H,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    return warped