import cv2
import os
from marker_detector import detect_marker
from pipeline import process_batch

# ==========================================
# CREATE NECESSARY FOLDERS
# ==========================================
from database import initialize_database

os.makedirs("temp_captures", exist_ok=True)
os.makedirs("output", exist_ok=True)

initialize_database()

cap = cv2.VideoCapture(1)

# ==========================================
# START CAMERA
# ==========================================
cap = cv2.VideoCapture(1)   # 0 = laptop cam, 1 = DroidCam

# ==========================================
# AUTO-DETECT NEXT BATCH NUMBER
# ==========================================
existing_batches = [
    f for f in os.listdir("output")
    if f.startswith("batch_") and f.endswith("_output.png")
]

batch_number = len(existing_batches) + 1

print(f"Starting from Batch {batch_number}")

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working.")
        break

    # Keep clean copy
    clean_frame = frame.copy()

    # Detect marker
    marker_found, cm_per_pixel = detect_marker(frame)

    # ==========================================
    # DISPLAY STATUS
    # ==========================================
    if marker_found:
        status = f"Marker Detected - Press C to Capture (Batch {batch_number})"
        color = (0, 255, 0)
    else:
        status = "No Marker - Capture Disabled"
        color = (0, 0, 255)

    cv2.putText(
        frame,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Scrap Scanner", frame)

    key = cv2.waitKey(1)

    # ==========================================
    # CAPTURE + PROCESS + SAVE
    # ==========================================
    if key == ord("c") and marker_found:

     capture_path = f"temp_captures/batch_{batch_number}_capture.png"

     cv2.imwrite(
        capture_path,
        clean_frame
     )

     print(f"Image captured and saved: {capture_path}")

     process_batch(
        image=clean_frame,
        batch_number=batch_number,
        capture_path=capture_path
     )

     batch_number += 1

     print(
        f"Next batch number will be: {batch_number}"
         )

    # ==========================================
    # QUIT
    # ==========================================
    if key == ord("q"):
        break

# ==========================================
# CLEANUP
# ==========================================
cap.release()
cv2.destroyAllWindows()