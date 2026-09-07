import cv2

MARKER_REAL_WIDTH_CM = 4.7

def detect_marker(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    aruco_dict = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50
    )

    detector = cv2.aruco.ArucoDetector(aruco_dict)

    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        return False, None

    marker_corners = corners[0][0]

    width_pixels = cv2.norm(
        marker_corners[0] - marker_corners[1]
    )

    cm_per_pixel = MARKER_REAL_WIDTH_CM / width_pixels

    return True, cm_per_pixel