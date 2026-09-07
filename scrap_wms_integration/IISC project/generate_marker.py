import cv2

aruco_dict = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

marker = cv2.aruco.generateImageMarker(
    aruco_dict,
    0,          # Marker ID
    1000        # Higher resolution for printing
)

cv2.imwrite("output/aruco_marker.png", marker)

print("Marker generated!")