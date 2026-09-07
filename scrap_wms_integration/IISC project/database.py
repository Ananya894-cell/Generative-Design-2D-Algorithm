import sqlite3
import json
import os
from datetime import datetime

DB_NAME = "scrap_inventory.db"


def initialize_database():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # ==========================
    # BATCHES TABLE
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS batches(
        batch_id INTEGER PRIMARY KEY AUTOINCREMENT,

        batch_name TEXT UNIQUE,

        capture_image_path TEXT,
        corrected_image_path TEXT,
        mask_image_path TEXT,
        annotated_image_path TEXT,

        total_scraps INTEGER,

        marker_width_cm REAL,
        cm_per_pixel REAL,

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # ==========================
    # SCRAP MEASUREMENTS
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS scraps_measurements(
        scrap_id INTEGER PRIMARY KEY AUTOINCREMENT,

        batch_id INTEGER,

        capture_name TEXT UNIQUE,

        piece_name TEXT,
        shape_type TEXT,

        vertices_count INTEGER,

        area_cm2 REAL,
        perimeter_cm REAL,

        bbox_width_cm REAL,
        bbox_height_cm REAL,

        centroid_x REAL,
        centroid_y REAL,

        centroid_x_cm REAL,
        centroid_y_cm REAL,

        crop_image_path TEXT,

        status TEXT DEFAULT 'available',

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(batch_id)
            REFERENCES batches(batch_id)
    )
    """)

    # ==========================
    # SEMANTIC TABLE
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS scraps_semantic(
        semantic_id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER,

        fill_ratio REAL,
        waste_ratio REAL,

        material_efficiency TEXT,

        regularity_score REAL,

        shape_confidence REAL,

        verified_shape INTEGER,

        flag_reason TEXT,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id)
    )
    """)

    # ==========================
    # VERTICES TABLE
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS vertices(
        vertex_id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER,

        label TEXT,
        x REAL,
        y REAL,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id)
    )
    """)

    # ==========================
    # EDGES TABLE
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS edges(
        edge_id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER,

        edge_name TEXT,
        length_cm REAL,
        edge_type TEXT,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id)
    )
    """)

    # ==========================
    # SPATIAL RELATIONSHIPS
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS spatial_relationships(
        relationship_id INTEGER PRIMARY KEY AUTOINCREMENT,

        batch_id INTEGER,

        source_piece TEXT,
        target_piece TEXT,

        distance_cm REAL,
        relationship TEXT,

        FOREIGN KEY(batch_id)
            REFERENCES batches(batch_id)
    )
    """)

    # ==========================
    # INVENTORY LOGS
    # ==========================
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS inventory_logs(
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER,

        previous_status TEXT,
        new_status TEXT,

        changed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id)
    )
    """)
    # ==========================
    # STORAGE LOCATIONS
    # ==========================

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS storage_locations(

        location_id INTEGER PRIMARY KEY AUTOINCREMENT,

        rack TEXT NOT NULL,
        shelf TEXT NOT NULL,
        bin TEXT NOT NULL,

        capacity INTEGER DEFAULT 1,

        occupied INTEGER DEFAULT 0,

        status TEXT DEFAULT 'Available',

        UNIQUE(rack, shelf, bin)
    )
    """)
    # ==========================
    # SCRAP STORAGE
    # ==========================

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS scrap_storage(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER NOT NULL,

        location_id INTEGER NOT NULL,

        stored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id),

        FOREIGN KEY(location_id)
            REFERENCES storage_locations(location_id)
    )
    """)
    # ==========================
    # MOVEMENT HISTORY
    # ==========================

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS movement_history(

        movement_id INTEGER PRIMARY KEY AUTOINCREMENT,

        scrap_id INTEGER,

        from_location INTEGER,

        to_location INTEGER,

        moved_by TEXT,

        movement_type TEXT,

        moved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(scrap_id)
            REFERENCES scraps_measurements(scrap_id)
    )
    """)
    
    # ==========================================
    # CREATE DEFAULT STORAGE LAYOUT
    # ==========================================

    cursor.execute("SELECT COUNT(*) FROM storage_locations")

    count = cursor.fetchone()[0]

    if count == 0:

     for rack in ["A", "B", "C"]:

        for shelf in [1, 2]:

            for bin_no in range(1, 4):

                cursor.execute("""
                    INSERT INTO storage_locations(
                        rack,
                        shelf,
                        bin
                    )
                    VALUES (?, ?, ?)
                """,
                (
                    rack,
                    str(shelf),
                    f"{bin_no:02d}"
                ))

    print("Default warehouse layout created.")
    conn.commit()
    conn.close()

    print("Database initialized successfully!")


def get_connection():
    return sqlite3.connect(DB_NAME)

import copy

def save_scrap_data(
    scrap_data,
    cm_per_pixel,
    batch_number
):
    """
    Save scrap measurements as a JSON file.
    This is kept temporarily for verification while migrating to SQLite.
    """

    os.makedirs("output", exist_ok=True)

    output_path = f"output/batch_{batch_number}_database.json"

    # Create a copy of scrap_data without the crop_image_path field
    filtered_scrap_data = []
    for scrap in scrap_data:
        scrap_copy = copy.deepcopy(scrap)
        scrap_copy.pop("crop_image_path", None)  # Remove crop_image_path if it exists
        filtered_scrap_data.append(scrap_copy)

    database = {
        "batch_number": batch_number,
        "asset_id": f"SESSION_{batch_number:03d}",
        "source": "scrap_measurement",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "cm_per_pixel": cm_per_pixel,
        "total_scraps": len(scrap_data),
        "scraps": filtered_scrap_data  # Use the filtered scrap data
    }

    with open(output_path, "w") as f:
        json.dump(database, f, indent=4)

    print(f"Measurement database saved: {output_path}")

def insert_batch(
        batch_name,
        capture_image_path,
        annotated_image_path,
        total_scraps,
        cm_per_pixel,
        marker_width_cm=4.7,
        corrected_image_path=None,
        mask_image_path=None
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO batches(
            batch_name,
            capture_image_path,
            corrected_image_path,
            mask_image_path,
            annotated_image_path,
            total_scraps,
            marker_width_cm,
            cm_per_pixel
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        batch_name,
        capture_image_path,
        corrected_image_path,
        mask_image_path,
        annotated_image_path,
        total_scraps,
        marker_width_cm,
        cm_per_pixel
    ))

    batch_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return batch_id

def insert_scrap_measurement(
    batch_id,
    batch_name,
    scrap
):

    conn = get_connection()
    cursor = conn.cursor()

    capture_name = (
        f"{batch_name}_{scrap['piece_name']}"
    )

    cursor.execute("""
        INSERT INTO scraps_measurements(

            batch_id,

            capture_name,

            piece_name,
            shape_type,

            vertices_count,

            area_cm2,
            perimeter_cm,
            bbox_width_cm,
            bbox_height_cm,

            centroid_x,
            centroid_y,

            centroid_x_cm,
            centroid_y_cm,
            
            crop_image_path,

            status

        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
    (
        batch_id,

        capture_name,

        scrap["piece_name"],
        scrap["shape_type"],

        scrap["vertices_count"],

        scrap["area_cm2"],

        scrap["perimeter_cm"], 
        scrap["bounding_box"]["width_cm"],
        scrap["bounding_box"]["height_cm"],

        scrap["centroid"]["x"],
        scrap["centroid"]["y"],

        scrap["centroid_cm"]["x"],
        scrap["centroid_cm"]["y"],

        scrap.get("crop_image_path"),

"available"
    ))

    scrap_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return scrap_id

def insert_scrap_semantic(
    scrap_id,
    scrap
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO scraps_semantic(

            scrap_id,

            fill_ratio,
            waste_ratio,

            material_efficiency,

            regularity_score,

            shape_confidence,

            verified_shape,

            flag_reason

        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """,
    (
        scrap_id,

        scrap["fill_ratio"],
        scrap["waste_ratio"],

        scrap["material_efficiency"],

        scrap["regularity_score"],

        scrap["shape_confidence"],

        int(scrap["verified_shape"]),   # SQLite stores booleans as 0/1

        scrap["flag_reason"]
    ))

    semantic_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return semantic_id

def insert_vertices(
    scrap_id,
    scrap
):

    conn = get_connection()
    cursor = conn.cursor()

    for label, point in scrap["vertex_labels"].items():

        cursor.execute(
            """
            INSERT INTO vertices(

                scrap_id,

                label,
                x,
                y

            )
            VALUES (?, ?, ?, ?)
            """,
        (
            scrap_id,

            label,
            point[0],
            point[1]
          )
        )

    conn.commit()
    conn.close()
    
def insert_edges(
    scrap_id,
    scrap
):

    conn = get_connection()
    cursor = conn.cursor()

    # -----------------------------
    # Outer Edges
    # -----------------------------
    for edge_name, length in scrap["outer_side_lengths_cm"].items():

        cursor.execute("""
            INSERT INTO edges(

                scrap_id,
                edge_name,
                length_cm,
                edge_type

            )
            VALUES (?, ?, ?, ?)
        """,
        (
            scrap_id,
            edge_name,
            length,
            "outer"
        ))

    # -----------------------------
    # Inner Edges (if any)
    # -----------------------------
    if "inner_side_lengths_cm" in scrap:

        for edge_name, length in scrap["inner_side_lengths_cm"].items():

            cursor.execute("""
                INSERT INTO edges(

                    scrap_id,
                    edge_name,
                    length_cm,
                    edge_type

                )
                VALUES (?, ?, ?, ?)
            """,
            (
                scrap_id,
                edge_name,
                length,
                "inner"
            ))

    conn.commit()
    conn.close()
    
def insert_spatial_relationships(
    batch_id,
    spatial_relationships
):

    conn = get_connection()
    cursor = conn.cursor()

    for relation in spatial_relationships:

        cursor.execute("""
            INSERT INTO spatial_relationships(

                batch_id,

                source_piece,
                target_piece,

                distance_cm,

                relationship

            )
            VALUES (?, ?, ?, ?, ?)
        """,
        (
            batch_id,

            relation["source"],
            relation["target"],

            relation["distance_cm"],

            relation["relationship"]
        ))

    conn.commit()
    conn.close()

def save_batch_to_database(
    batch_name,
    capture_image_path,
    corrected_image_path,
    mask_image_path,
    annotated_image_path,
    scrap_data,
    spatial_relationships,
    cm_per_pixel,
    marker_width_cm=4.7
):
    """
    Saves one complete capture batch into the SQLite database.
    """

    # -----------------------------
    # 1. Insert Batch
    # -----------------------------
    batch_id = insert_batch(
        batch_name=batch_name,
        capture_image_path=capture_image_path,
        corrected_image_path=corrected_image_path,
        mask_image_path=mask_image_path,
        annotated_image_path=annotated_image_path,
        total_scraps=len(scrap_data),
        marker_width_cm=marker_width_cm,
        cm_per_pixel=cm_per_pixel
    )

    print(f"Batch inserted with ID: {batch_id}")

    # -----------------------------
    # 2. Insert Scrap Measurements
    # -----------------------------
    for scrap in scrap_data:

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
        f"Saved {scrap['piece_name']} "
        f"(Scrap ID: {scrap_id})"
    )

# Save all relationships after all scraps
    insert_spatial_relationships(
    batch_id,
    spatial_relationships
    )

    print("Batch successfully saved to SQLite.")

if __name__ == "__main__":
    initialize_database()
    
    