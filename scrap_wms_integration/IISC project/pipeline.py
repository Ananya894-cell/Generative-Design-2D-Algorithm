import os
import cv2
import numpy as np

from marker_detector import detect_marker
from scrap_detector import process_scrap

from database import (
    save_scrap_data,
    save_batch_to_database
)

from semantic_database import save_semantic_data


# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_FOLDER = "output"
CROP_FOLDER = "crops"


def process_batch(
    image,
    batch_number,
    capture_path
):
    """
    Complete processing pipeline for one captured image.

    Performs:
        - Marker Detection
        - Scrap Detection
        - Crop Generation
        - Annotated Image
        - Measurement JSON
        - Semantic JSON
        - SQLite Storage

    Returns
    -------
    bool
        True if successful.
    """

    # ------------------------------------------
    # Marker Detection
    # ------------------------------------------

    marker_found, cm_per_pixel = detect_marker(image)

    if not marker_found:

        print(
            f"[Batch {batch_number}] "
            "Marker not detected."
        )

        return False

    print(
        f"Scale: {cm_per_pixel:.6f} cm/pixel"
    )

    clean_frame = image.copy()

    # ------------------------------------------
    # Scrap Detection
    # ------------------------------------------

    annotated, scrap_data, spatial_relationships, corrected_image = process_scrap(
    clean_frame,
    cm_per_pixel
)

    print(
        f"Detected {len(scrap_data)} scrap(s)"
    )

    # ------------------------------------------
    # Create Crop Folder
    # ------------------------------------------

    crop_folder = os.path.join(
        OUTPUT_FOLDER,
        CROP_FOLDER,
        f"batch_{batch_number}"
    )

    os.makedirs(
        crop_folder,
        exist_ok=True
    )

    # ------------------------------------------
    # Save Crops
    # ------------------------------------------

    for scrap in scrap_data:

        vertices = np.array(
            list(scrap["vertex_labels"].values()),
            dtype=np.int32
        )

        x, y, w, h = cv2.boundingRect(vertices)

        padding = 10

        x = max(0, x - padding)
        y = max(0, y - padding)

        w = min(
            clean_frame.shape[1] - x,
            w + (2 * padding)
        )

        h = min(
            clean_frame.shape[0] - y,
            h + (2 * padding)
        )

        crop = corrected_image[
        y:y+h,
        x:x+w
        ]

        crop_path = os.path.join(
            crop_folder,
            f"{scrap['piece_name']}.png"
        )

        if crop.size == 0:
         print(f"Skipping empty crop for {scrap['piece_name']}")
         continue

        cv2.imwrite(
        crop_path,
        crop
      )

        scrap["crop_image_path"] = crop_path
        
        corrected_output_path = os.path.join(
         OUTPUT_FOLDER,
         f"batch_{batch_number}_corrected.png"
        )

        cv2.imwrite(
         corrected_output_path,
         corrected_image
        )
            # ------------------------------------------
    # Save Annotated Output
    # ------------------------------------------

    annotated_output_path = os.path.join(
        OUTPUT_FOLDER,
        f"batch_{batch_number}_output.png"
    )

    cv2.imwrite(
        annotated_output_path,
        annotated
    )

    print(
        f"Annotated image saved: {annotated_output_path}"
    )

    # ------------------------------------------
    # Save Measurement JSON
    # ------------------------------------------

    save_scrap_data(
        scrap_data,
        cm_per_pixel,
        batch_number
    )

    # ------------------------------------------
    # Save Semantic JSON
    # ------------------------------------------

    save_semantic_data(
        scrap_data,
        spatial_relationships,
        batch_number
    )

    # ------------------------------------------
    # Save SQLite Database
    # ------------------------------------------

    save_batch_to_database(

        batch_name=f"batch_{batch_number}",

        capture_image_path=capture_path,

        corrected_image_path=corrected_output_path,

        mask_image_path=None,

        annotated_image_path=annotated_output_path,

        scrap_data=scrap_data,

        spatial_relationships=spatial_relationships,

        cm_per_pixel=cm_per_pixel

    )

    # ------------------------------------------
    # Console Output
    # ------------------------------------------

    print("\nDetected Pieces")

    for scrap in scrap_data:

        print("-" * 50)
        print(f"Piece : {scrap['piece_name']}")
        print(f"Shape : {scrap['shape_type']}")
        print(f"Area  : {scrap['area_cm2']} cm²")
        print(f"Status: Saved")

    print("-" * 50)
    print(f"Batch {batch_number} completed.\n")

    return True