import os
import cv2

from database import initialize_database
from pipeline import process_batch

# ==========================================
# CONFIGURATION
# ==========================================

CAPTURE_FOLDER = "temp_captures"


def get_batch_number(filename):
    """
    Extract batch number from filenames like:
    batch_1_capture.png
    """
    try:
        return int(filename.split("_")[1])
    except (IndexError, ValueError):
        return 999999


def main():

    print("=" * 60)
    print(" REBUILDING ALL BATCHES ")
    print("=" * 60)

    # Create database if it doesn't exist
    initialize_database()

    if not os.path.exists(CAPTURE_FOLDER):
        print(f"Folder '{CAPTURE_FOLDER}' not found.")
        return

    image_files = sorted(
        [
            f for f in os.listdir(CAPTURE_FOLDER)
            if f.lower().endswith(".png")
        ],
        key=get_batch_number
    )

    if not image_files:
        print("No capture images found.")
        return

    print(f"\nFound {len(image_files)} capture(s).\n")

    success_count = 0
    failed_count = 0

    for filename in image_files:

        batch_number = get_batch_number(filename)

        image_path = os.path.join(
            CAPTURE_FOLDER,
            filename
        )

        print("\n" + "=" * 60)
        print(f"Processing Batch {batch_number}")
        print("=" * 60)

        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read {filename}")
            failed_count += 1
            continue

        success = process_batch(
        image=image,
        batch_number=batch_number,
        capture_path=image_path
        )

        if success:
            success_count += 1
        else:
            failed_count += 1

    print("\n" + "=" * 60)
    print(" REBUILD FINISHED ")
    print("=" * 60)

    print(f"Successful batches : {success_count}")
    print(f"Failed batches     : {failed_count}")


if __name__ == "__main__":
    main()