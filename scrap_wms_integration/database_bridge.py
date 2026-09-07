"""
Bridge ScrapWMS SQLite inventory into the existing Generative Design 2D inventory.

This module is intentionally isolated from Phase 1-4. It only reads the
ScrapWMS database and converts valid scraps into the same world-coordinate
InventoryPiece representation used by the existing JSON inventory loader.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon
from shapely.validation import make_valid

# ---------------------------------------------------------------------------
# ScrapWMS location
# ---------------------------------------------------------------------------

SCRAP_WMS_ROOT = Path(__file__).resolve().parent / "IISC project"
DATABASE_PATH = SCRAP_WMS_ROOT / "scrap_inventory.db"

# Keep the same physical-to-world conversion used by the existing JSON loader.
TARGET_PHYSICAL_WIDTH_CM = 20.0
DEFAULT_BOUNDS_WIDTH = 600.0
WORLD_UNITS_PER_CM = DEFAULT_BOUNDS_WIDTH / TARGET_PHYSICAL_WIDTH_CM  # 30

# Import the project's existing model without changing it.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import InventoryPiece  # noqa: E402


def get_database_path(database_path: Optional[Path | str] = None) -> Path:
    return Path(database_path) if database_path else DATABASE_PATH


def get_connection(
    database_path: Optional[Path | str] = None,
) -> sqlite3.Connection:
    """Open the ScrapWMS database read-only."""
    db_path = get_database_path(database_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"ScrapWMS database was not found:\n{db_path}"
        )

    # Read-only so the bridge never modifies the ScrapWMS database.
    uri = f"file:{db_path.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _vertex_rows_to_points(
    rows: Sequence[Tuple[str, float, float]],
) -> List[Tuple[float, float]]:
    """
    Convert stored vertex rows to polygon points while preserving the database
    vertex order.

    IMPORTANT:
    The SQL query already uses ORDER BY vertex_id ASC. Sorting these rows again
    by the human-readable label can scramble contours such as 1, 2, 10, ...
    and can produce an incorrect polygon. Preserve the DB order exactly.
    """
    points: List[Tuple[float, float]] = []

    for _, x, y in rows:
        try:
            points.append((float(x), float(y)))
        except (TypeError, ValueError):
            continue

    return points


def _build_world_polygon(
    points_px: Sequence[Tuple[float, float]],
    cm_per_pixel: float,
    shape_type: str = "irregular",
    outer_vertex_count: Optional[int] = None,
) -> Optional[Polygon]:
    """
    Convert ScrapWMS image pixels into the same world coordinates as the
    existing JSON inventory loader:

        pixel -> cm -> flip Y -> world units
    """
    if len(points_px) < 3:
        return None

    try:
        cm = float(cm_per_pixel)
    except (TypeError, ValueError):
        cm = 1.0

    if cm <= 0:
        cm = 1.0

    # 1. Pixel -> cm
    points_cm = [(x * cm, y * cm) for x, y in points_px]

    # 2. Flip Y exactly like the existing JSON inventory loader.
    max_y_cm = max(y for _, y in points_cm)
    points_flipped = [(x, max_y_cm - y) for x, y in points_cm]

    # 3. Build and validate.
    # ScrapWMS stores frame vertices as the outer contour first and the inner
    # contour immediately after it.  Those two contours must not be joined into
    # one ring: doing so creates a self-intersecting polygon and can change the
    # recovered shape/area dramatically.
    if str(shape_type).lower() == "frame" and outer_vertex_count:
        n_outer = int(outer_vertex_count)
        if 3 <= n_outer < len(points_flipped) and len(points_flipped) - n_outer >= 3:
            outer = points_flipped[:n_outer]
            inner = points_flipped[n_outer:]
            poly = make_valid(Polygon(outer, [inner]))
        else:
            poly = make_valid(Polygon(points_flipped))
    else:
        poly = make_valid(Polygon(points_flipped))
    if poly.is_empty or poly.area <= 0:
        return None

    # InventoryPiece expects one polygon. Keep the largest valid component,
    # matching the existing single-piece assumption.
    if isinstance(poly, MultiPolygon):
        candidates = [
            g for g in poly.geoms
            if not g.is_empty and g.area > 0
        ]
        if not candidates:
            return None
        poly = max(candidates, key=lambda g: g.area)

    if not isinstance(poly, Polygon):
        return None

    # 4. cm -> pipeline world units.
    poly = affinity.scale(
        poly,
        xfact=WORLD_UNITS_PER_CM,
        yfact=WORLD_UNITS_PER_CM,
        origin=(0, 0),
    )

    return poly if not poly.is_empty and poly.area > 0 else None


def load_scrap_records(
    database_path: Optional[Path | str] = None,
    available_only: bool = True,
) -> List[Dict]:
    """Read valid ScrapWMS scraps and reconstruct their world polygons."""
    conn = get_connection(database_path)

    try:
        cursor = conn.cursor()

        status_clause = (
            "AND sm.status = 'available'"
            if available_only
            else ""
        )

        cursor.execute(
            f"""
            SELECT
                sm.scrap_id,
                sm.batch_id,
                sm.piece_name,
                sm.shape_type,
                sm.area_cm2,
                sm.perimeter_cm,
                sm.status,
                sm.vertices_count,
                b.batch_name,
                b.cm_per_pixel
            FROM scraps_measurements AS sm
            LEFT JOIN batches AS b
                ON b.batch_id = sm.batch_id
            WHERE 1 = 1
            {status_clause}
            ORDER BY sm.scrap_id ASC
            """
        )

        records: List[Dict] = []

        for row in cursor.fetchall():
            (
                scrap_id,
                batch_id,
                piece_name,
                shape_type,
                area_cm2,
                perimeter_cm,
                status,
                vertices_count,
                batch_name,
                cm_per_pixel,
            ) = row

            cursor.execute(
                """
                SELECT label, x, y
                FROM vertices
                WHERE scrap_id = ?
                ORDER BY vertex_id ASC
                """,
                (scrap_id,),
            )

            points_px = _vertex_rows_to_points(cursor.fetchall())
            polygon = _build_world_polygon(
                points_px,
                cm_per_pixel,
                shape_type=str(shape_type or "irregular"),
                outer_vertex_count=vertices_count,
            )

            if polygon is None:
                continue

            safe_name = str(piece_name or "scrap")
            unique_piece_id = (
                f"scrap_wms_batch_{batch_id}_"
                f"scrap_{scrap_id}_{safe_name}"
            )

            records.append(
                {
                    "scrap_id": int(scrap_id),
                    "batch_id": batch_id,
                    "batch_name": batch_name,
                    "piece_id": unique_piece_id,
                    "source_piece_name": safe_name,
                    "shape_type": str(shape_type or "irregular"),
                    "vertices_count": int(vertices_count or 0),
                    "area_cm2": float(area_cm2 or 0.0),
                    "perimeter_cm": float(perimeter_cm or 0.0),
                    "cm_per_pixel": float(cm_per_pixel or 0.0),
                    "status": str(status or "available"),
                    "points_px": points_px,
                    "polygon": polygon,
                }
            )

        return records

    finally:
        conn.close()


def load_inventory_pieces(
    database_path: Optional[Path | str] = None,
    available_only: bool = True,
) -> List[InventoryPiece]:
    """Return ScrapWMS scraps in the project's existing InventoryPiece format."""
    records = load_scrap_records(
        database_path=database_path,
        available_only=available_only,
    )

    inventory: List[InventoryPiece] = []

    for record in records:
        try:
            inventory.append(
                InventoryPiece(
                    piece_id=record["piece_id"],
                    polygon=record["polygon"],
                    material="scrap_wms",
                )
            )
        except Exception:
            continue

    return inventory


def inventory_summary(
    database_path: Optional[Path | str] = None,
) -> Dict[str, object]:
    records = load_scrap_records(database_path=database_path)

    return {
        "database_path": str(get_database_path(database_path)),
        "scrap_records_loaded": len(records),
        "piece_ids": [r["piece_id"] for r in records],
        "polygon_areas": [
            round(float(r["polygon"].area), 3)
            for r in records
        ],
    }


if __name__ == "__main__":
    summary = inventory_summary()

    print("ScrapWMS database bridge test")
    print("-" * 40)
    print("Database:", summary["database_path"])
    print(
        "Valid ScrapWMS world polygons:",
        summary["scrap_records_loaded"],
    )

    for piece_id, area in zip(
        summary["piece_ids"],
        summary["polygon_areas"],
    ):
        print(f"  {piece_id}: world_area={area}")
