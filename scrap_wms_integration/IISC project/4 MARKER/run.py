import os
import cv2
from calibration import draw_edge_centers
from four_marker_perspective import (
    detect_markers,
    correct_perspective
)

# ==========================================
# INPUT IMAGE
# ==========================================

INPUT_IMAGE = "input/test.jpeg"

image = cv2.imread(INPUT_IMAGE)

if image is None:
    raise FileNotFoundError(f"Cannot load {INPUT_IMAGE}")

# ==========================================
# DETECT MARKERS
# ==========================================

debug_image, markers = detect_markers(image)

print(f"\nDetected {len(markers)} markers\n")

for marker_id, marker in markers.items():
    print(f"Marker {marker_id}")
    print(marker)
    
edge_debug = draw_edge_centers(image, markers)

cv2.imwrite(
    "output/debug/edge_centers.jpg",
    edge_debug
)

print("Saved: output/debug/edge_centers.jpg")    

# ==========================================
# SAVE DEBUG IMAGE
# ==========================================

os.makedirs("output/debug", exist_ok=True)

debug_path = "output/debug/detected_markers.jpg"

cv2.imwrite(debug_path, debug_image)

print(f"\nSaved: {debug_path}")

# ==========================================
# PERSPECTIVE CORRECTION
# ==========================================

warped = correct_perspective(image, markers)

# ==========================================
# SAVE CORRECTED IMAGE
# ==========================================

os.makedirs("output/corrected", exist_ok=True)

warped_path = "output/corrected/warped.jpg"

cv2.imwrite(warped_path, warped)

print(f"Saved: {warped_path}")

print("\nPerspective correction complete!")