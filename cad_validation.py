"""
CAD/DXF validation helpers.

This module is intentionally read-only:
- it does not edit the DXF
- it does not modify Phase 1-4
- it does not change JSON or ScrapWMS placement
- it does not block the existing DXF export

It reports geometry problems found in the exported DXF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import ezdxf
from shapely.geometry import Polygon


# A zero setting means: detect profiles that touch each other.
# A positive setting means: enforce that many world units of clearance.
DEFAULT_MIN_CLEARANCE = 0.0

# Tiny tolerance only for numerical comparisons.
GEOMETRY_TOLERANCE = 1.0e-6


def _points_from_lwpolyline(entity) -> List[Tuple[float, float]]:
    """Read the XY vertices from a lightweight polyline."""
    return [
        (float(point[0]), float(point[1]))
        for point in entity.get_points("xy")
    ]


def _closed_ring(points: List[Tuple[float, float]]) -> bool:
    """Check whether a polygon profile is explicitly closed."""
    if len(points) < 3:
        return False

    first = points[0]
    last = points[-1]

    return (
        abs(first[0] - last[0]) <= GEOMETRY_TOLERANCE
        and abs(first[1] - last[1]) <= GEOMETRY_TOLERANCE
    )


def _has_duplicate_edges(points: List[Tuple[float, float]]) -> bool:
    """Check repeated undirected line segments within one profile."""
    if len(points) < 2:
        return False

    seen = set()

    for i in range(len(points) - 1):
        a = points[i]
        b = points[i + 1]

        key_a = (
            round(a[0], 9),
            round(a[1], 9),
        )
        key_b = (
            round(b[0], 9),
            round(b[1], 9),
        )

        edge = tuple(sorted((key_a, key_b)))

        if edge in seen:
            return True

        seen.add(edge)

    return False


def _ring_is_valid(points: List[Tuple[float, float]]) -> bool:
    """Check polygon validity and self-intersection using Shapely."""
    if not _closed_ring(points):
        return False

    polygon = Polygon(points)

    if polygon.is_empty or polygon.area <= GEOMETRY_TOLERANCE:
        return False

    return polygon.is_valid


def _collect_piece_profiles(doc):
    """
    Return (entity, points, polygon) entries for PIECES-layer closed profiles.
    Open/non-polygon profiles are still returned with polygon=None so they can
    be reported as validation failures.
    """
    profiles = []

    for entity in doc.modelspace():
        if entity.dxftype() != "LWPOLYLINE":
            continue

        layer = str(entity.dxf.layer).upper()
        if layer != "PIECES":
            continue

        points = _points_from_lwpolyline(entity)

        polygon = None
        if _closed_ring(points):
            try:
                candidate = Polygon(points)
                if not candidate.is_empty and candidate.area > GEOMETRY_TOLERANCE:
                    polygon = candidate
            except Exception:
                polygon = None

        profiles.append((entity, points, polygon))

    return profiles


def validate_dxf(
    dxf_path: str | Path,
    min_clearance: float = DEFAULT_MIN_CLEARANCE,
) -> Dict[str, object]:
    """
    Validate an exported DXF without changing it.

    Checks:
      1. Closed profiles
      2. Self-intersections / invalid polygons
      3. Duplicate edges
      4. Clearance/touching between separate PIECES profiles

    Returns a dictionary containing the validation status and details.
    """
    path = Path(dxf_path)

    if not path.exists():
        raise FileNotFoundError(f"DXF file not found: {path}")

    doc = ezdxf.readfile(path)
    profiles = _collect_piece_profiles(doc)

    messages: List[str] = []
    valid = True

    open_profiles = 0
    duplicate_edges = 0
    invalid_profiles = 0

    polygons: List[Polygon] = []

    # ---------------------------------------------------------
    # 1-3. Validate each exported PIECES profile.
    # ---------------------------------------------------------
    for index, (_, points, polygon) in enumerate(profiles, start=1):

        if not _closed_ring(points):
            valid = False
            open_profiles += 1
            messages.append(
                f"Piece profile {index}: open profile (not closed)."
            )
            continue

        if _has_duplicate_edges(points):
            valid = False
            duplicate_edges += 1
            messages.append(
                f"Piece profile {index}: duplicate edge detected."
            )

        if not _ring_is_valid(points):
            valid = False
            invalid_profiles += 1
            messages.append(
                f"Piece profile {index}: invalid polygon or self-intersection."
            )
            continue

        polygons.append(polygon)

    # ---------------------------------------------------------
    # 4. Clearance between separate PIECES profiles.
    #
    # With the default 0.0 setting, touching profiles are reported.
    # With a positive setting, that value becomes the required clearance.
    # ---------------------------------------------------------
    clearance_required = max(0.0, float(min_clearance))
    minimum_clearance = None

    if len(polygons) > 1:
        pair_distances = []

        for i in range(len(polygons)):
            for j in range(i + 1, len(polygons)):
                distance = float(polygons[i].distance(polygons[j]))
                pair_distances.append(distance)

                if clearance_required <= GEOMETRY_TOLERANCE:
                    if distance <= GEOMETRY_TOLERANCE:
                        valid = False
                        messages.append(
                            f"Pieces {i + 1} and {j + 1}: "
                            "profiles touch; no clearance is present."
                        )
                elif distance + GEOMETRY_TOLERANCE < clearance_required:
                    valid = False
                    messages.append(
                        f"Pieces {i + 1} and {j + 1}: "
                        f"clearance {distance:.6f} is below the "
                        f"minimum {clearance_required:.6f}."
                    )

        if pair_distances:
            minimum_clearance = min(pair_distances)

    if not profiles:
        valid = False
        messages.append("No PIECES-layer profiles were found.")

    if valid:
        messages.append(
            f"Validated {len(profiles)} PIECES profile(s): "
            "closed and valid, no duplicate edges, and the "
            "piece-clearance check passed."
        )

    return {
        "valid": valid,
        "messages": messages,
        "profile_count": len(profiles),
        "open_profiles": open_profiles,
        "duplicate_edges": duplicate_edges,
        "invalid_profiles": invalid_profiles,
        "minimum_clearance": minimum_clearance,
        "required_clearance": clearance_required,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate a DXF file.")
    parser.add_argument("dxf", help="Path to the DXF file.")
    parser.add_argument(
        "--min-clearance",
        type=float,
        default=DEFAULT_MIN_CLEARANCE,
        help=(
            "Required minimum distance between PIECES profiles. "
            "Default 0 checks for touching."
        ),
    )
    args = parser.parse_args()

    result = validate_dxf(
        args.dxf,
        min_clearance=args.min_clearance,
    )

    print("DXF validation:", "PASS" if result["valid"] else "FAIL")
    print("Profiles:", result["profile_count"])
    print("Open profiles:", result["open_profiles"])
    print("Duplicate edges:", result["duplicate_edges"])
    print("Invalid/self-intersecting profiles:", result["invalid_profiles"])

    if result["minimum_clearance"] is not None:
        print(
            "Minimum piece clearance:",
            f"{result['minimum_clearance']:.6f}",
        )

    for message in result["messages"]:
        print(f"  - {message}")
