import cv2
import os

# Create output folder
os.makedirs("markers", exist_ok=True)

# Load dictionary
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Generate IDs 0–3
for marker_id in range(4):
    marker = cv2.aruco.generateImageMarker(
        aruco_dict,
        marker_id,
        500  # image size in pixels
    )

    filename = f"markers/marker_{marker_id}.png"
    cv2.imwrite(filename, marker)

    print(f"Saved {filename}")

print("Done!")