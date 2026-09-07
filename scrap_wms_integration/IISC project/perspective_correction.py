import cv2
import numpy as np


def correct_perspective(image):
    """
    Detect ArUco marker.
    Use its top edge angle to detect tilt.
    Rotate full image without cropping.
    """

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # ArUco setup
    aruco_dict = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50
    )

    aruco_params = cv2.aruco.DetectorParameters()

    detector = cv2.aruco.ArucoDetector(
        aruco_dict,
        aruco_params
    )

    corners, ids, _ = detector.detectMarkers(gray)

    # If no marker found
    if ids is None:
        print("ArUco marker not found. Skipping correction.")
        return image

    # Take first detected marker
    marker = corners[0][0]

    # Marker top edge points
    p1 = marker[0]
    p2 = marker[1]

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    # Calculate tilt angle
    angle = np.degrees(
        np.arctan2(dy, dx)
    )

    print("Detected tilt angle:", round(angle, 2))

    # If almost straight, skip
    if abs(angle) < 2:
        print("No significant tilt detected.")
        return image

    # Center of image
    center = (
        width // 2,
        height // 2
    )

    # Rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # Compute new canvas size
    cos = abs(rotation_matrix[0, 0])
    sin = abs(rotation_matrix[0, 1])

    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))

    # Shift image center to avoid cropping
    rotation_matrix[0, 2] += (
        new_width / 2
    ) - center[0]

    rotation_matrix[1, 2] += (
        new_height / 2
    ) - center[1]

    # Rotate without cutting
    corrected = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_width, new_height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    print("Perspective correction applied.")

    return corrected