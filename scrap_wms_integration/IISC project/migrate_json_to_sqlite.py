import os
import json

from database import (
    initialize_database,
    insert_batch,
    insert_scrap_measurement,
    insert_scrap_semantic,
    insert_vertices,
    insert_edges,
    insert_spatial_relationships
)

# ==========================================
# CONFIG
# ==========================================
OUTPUT_FOLDER = "output"

# ==========================================
# INITIALIZE DATABASE
# ==========================================
initialize_database()

# ==========================================
# FIND ALL BATCH DATABASE FILES
# ==========================================
batch_files = sorted(
    [
        f for f in os.listdir(OUTPUT_FOLDER)
        if f.endswith("_database.json")
    ],
    key=lambda x: int(x.split("_")[1])
)

print(f"\nFound {len(batch_files)} batches.\n")

# ==========================================
# PROCESS EACH BATCH
# ==========================================
for db_file in batch_files:

    # --------------------------------------
    # Load Measurement JSON
    # --------------------------------------
    measurement_path = os.path.join(OUTPUT_FOLDER, db_file)

    with open(measurement_path, "r") as f:
        measurement_data = json.load(f)

    # --------------------------------------
    # Load Semantic JSON
    # --------------------------------------
    semantic_path = measurement_path.replace(
        "_database.json",
        "_semantic.json"
    )

    if not os.path.exists(semantic_path):
        print(f"Skipping {db_file} (semantic file missing)")
        continue

    with open(semantic_path, "r") as f:
        semantic_data = json.load(f)

    batch_number = measurement_data["batch_number"]
    batch_name = f"batch_{batch_number}"

    print("=" * 60)
    print(f"Migrating {batch_name}")
    print("=" * 60)

    # --------------------------------------
    # Image Paths
    # --------------------------------------
    capture_image_path = f"temp_captures/batch_{batch_number}_capture.png"
    corrected_image_path = f"output/batch_{batch_number}_corrected.png"
    mask_image_path = f"output/batch_{batch_number}_mask.png"
    annotated_image_path = f"output/batch_{batch_number}_output.png"

    if not os.path.exists(capture_image_path):
        capture_image_path = None

    if not os.path.exists(corrected_image_path):
        corrected_image_path = None

    if not os.path.exists(mask_image_path):
        mask_image_path = None

    if not os.path.exists(annotated_image_path):
        annotated_image_path = None

    # --------------------------------------
    # Insert Batch
    # --------------------------------------
    batch_id = insert_batch(
        batch_name=batch_name,
        capture_image_path=capture_image_path,
        corrected_image_path=corrected_image_path,
        mask_image_path=mask_image_path,
        annotated_image_path=annotated_image_path,
        total_scraps=measurement_data["total_scraps"],
        cm_per_pixel=measurement_data["cm_per_pixel"]
    )

    print(f"Batch inserted (ID = {batch_id})")

    # --------------------------------------
    # Insert Scraps
    # --------------------------------------
    for scrap in measurement_data["scraps"]:

        perimeter = round(
            sum(scrap["outer_side_lengths_cm"].values()),
            2
        )

        scrap["perimeter_cm"] = perimeter

        scrap_id = insert_scrap_measurement(
            batch_id=batch_id,
            batch_name=batch_name,
            scrap=scrap
        )

        insert_scrap_semantic(
            scrap_id,
            scrap
        )

        insert_vertices(
            scrap_id,
            scrap
        )

        insert_edges(
            scrap_id,
            scrap
        )

        print(
            f"   ✓ {scrap['piece_name']} "
            f"(Perimeter = {perimeter} cm)"
        )

    # --------------------------------------
    # Spatial Relationships
    # --------------------------------------
    insert_spatial_relationships(
        batch_id,
        semantic_data["spatial_relationships"]
    )

    print("Spatial relationships saved.\n")

print("=" * 60)
print("ALL BATCHES MIGRATED SUCCESSFULLY")
print("=" * 60)