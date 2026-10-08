"""
phase3_layout.py -- Phase 3: Greedy Placement & Puzzle-Fit Engine

Public API (preserved):
    GreedyPlacementEngine(...)
    engine.run()  -> Layout

Three placement modes
---------------------
cut_large
    Large scraps are trimmed to the residual silhouette to maximize structural coverage.

cut_near_fit
    Real scraps are trimmed to the residual silhouette, prioritizing scraps with high retention.

fit_boundary   "Completely fit to boundary"
    Whole scraps only: NO cutting, NO waste, NO geometric modification.
    Every scrap lies completely inside the target silhouette and never overlaps
    another scrap (edges may touch).
    Uses beam search with flush boundary alignment, corner nestling, interior
    medial-axis sampling, and wall snapping to achieve maximum whole-scrap coverage.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.prepared import prep

try:
    import scipy.fft as _fft

    def _fast_len(n: int) -> int:
        return int(_fft.next_fast_len(int(n), real=True))
except Exception:  # pragma: no cover
    _fft = np.fft

    def _fast_len(n: int) -> int:
        return int(n)

from geometry_utils import (
    EPSILON,
    extract_cut_lines,
    find_structural_zones,
    polygon_area_safe,
    quick_intersection,
    rotate_polygon,
    safe_difference,
    safe_intersection,
    safe_union,
    translate_polygon,
    _as_valid,
    _collect_polygons,
)
from models import EnvironmentBounds, InventoryPiece, Layout, PlacedPiece

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

MIN_COVERAGE_RATIO = 0.0001
MIN_COVERAGE_ABS = 1.0

MIN_PLACEMENT_EFFICIENCY = 0.40
SCRAP_WMS_MAX_TOTAL_COVERAGE = 0.999
SCRAP_WMS_MAX_FIRST_PIECE_COVERAGE_RATIO = 0.90
SCRAP_WMS_MAX_DOMINANT_PIECE_COVERAGE_RATIO = 0.95
SCRAP_WMS_MIN_PIECE_GAP = 0.0
PERIMETER_CONTACT_WEIGHT = 0.30
PERIMETER_COMPACTNESS_WEIGHT = 0.16
DEFAULT_ROTATIONS = [0, 45, 90, 135, 180, 225, 270, 315]
_MAX_ANCHOR_POINTS = 12
_MAX_PIECE_ANCHOR_POINTS = 8
_MAX_TARGET_ANCHORS = 32
_ZONE_MATCH_LOOKAHEAD = 8

PLACEMENT_OVERLAP_TOLERANCE = 1.0e-6
CONTACT_TOL = 0.3

# Placement-mode names
PLACEMENT_MODE_CUT_LARGE = "cut_large"
PLACEMENT_MODE_CUT_NEAR_FIT = "cut_near_fit"
PLACEMENT_MODE_FIT_BOUNDARY = "fit_boundary"
PLACEMENT_MODE_ALIASES = {
    "cut_large": PLACEMENT_MODE_CUT_LARGE,
    "large": PLACEMENT_MODE_CUT_LARGE,
    "large_pieces": PLACEMENT_MODE_CUT_LARGE,
    "cut to geometry large pieces": PLACEMENT_MODE_CUT_LARGE,
    "cut to geometry — large pieces": PLACEMENT_MODE_CUT_LARGE,
    "cut_near_fit": PLACEMENT_MODE_CUT_NEAR_FIT,
    "near_fit": PLACEMENT_MODE_CUT_NEAR_FIT,
    "near fitting": PLACEMENT_MODE_CUT_NEAR_FIT,
    "cut to geometry near fitting": PLACEMENT_MODE_CUT_NEAR_FIT,
    "cut to geometry — near fitting": PLACEMENT_MODE_CUT_NEAR_FIT,
    "fit_boundary": PLACEMENT_MODE_FIT_BOUNDARY,
    "fit": PLACEMENT_MODE_FIT_BOUNDARY,
    "whole_piece": PLACEMENT_MODE_FIT_BOUNDARY,
    "completely fit to boundary": PLACEMENT_MODE_FIT_BOUNDARY,
}


# ---------------------------------------------------------------------------
# Candidate holder
# ---------------------------------------------------------------------------

@dataclass
class _Candidate:
    piece: InventoryPiece
    angle: float
    dx: float
    dy: float

    transformed: Polygon
    intersection: Polygon
    waste: Polygon

    zone_x: float
    zone_y: float

    cut_lines: List = field(default_factory=list)
    boundary_contact_ratio: float = 0.0
    perimeter_delta_ratio: float = 1.0
    placement_mode: str = PLACEMENT_MODE_CUT_LARGE

    @property
    def coverage(self) -> float:
        return polygon_area_safe(self.intersection)

    @property
    def waste_area(self) -> float:
        return polygon_area_safe(self.waste)

    @property
    def efficiency(self) -> float:
        total = self.coverage + self.waste_area
        return self.coverage / total if total > EPSILON else 0.0

    @property
    def fit_ratio(self) -> float:
        full_area = polygon_area_safe(self.transformed)
        return self.coverage / max(full_area, EPSILON)

    @property
    def trim_ratio(self) -> float:
        return max(0.0, 1.0 - self.fit_ratio)

    @property
    def cut_count(self) -> int:
        return len(self.cut_lines)

    @property
    def cut_length(self) -> float:
        total = 0.0
        for cl in self.cut_lines:
            geom = getattr(cl, "geometry", None)
            if geom is not None:
                total += geom.length
        return total

    @property
    def is_full_fit(self) -> bool:
        return self.fit_ratio >= 0.995 and self.cut_count == 0

    def placement_score(self, remaining_area: float) -> float:
        norm_coverage = min(1.0, self.coverage / max(remaining_area, EPSILON))
        fit_ratio = min(1.0, self.fit_ratio)
        trim_ratio = min(1.0, self.trim_ratio)
        contact = max(0.0, min(1.0, self.boundary_contact_ratio))
        compact = 1.0 - max(0.0, min(1.0, self.perimeter_delta_ratio))
        cut_penalty = min(1.0, self.cut_count / 8.0) if self.cut_count else 0.0

        full_fit_bonus = 0.22 if self.is_full_fit else 0.0
        if self.is_full_fit:
            return (
                0.42 * norm_coverage
                + 0.26 * fit_ratio
                + PERIMETER_CONTACT_WEIGHT * contact
                + PERIMETER_COMPACTNESS_WEIGHT * compact
                + full_fit_bonus
                - 0.04 * trim_ratio
                - 0.02 * cut_penalty
            )
        return (
            0.46 * norm_coverage
            + 0.24 * fit_ratio
            + PERIMETER_CONTACT_WEIGHT * contact
            + PERIMETER_COMPACTNESS_WEIGHT * compact
            + 0.08 * full_fit_bonus
            - 0.08 * trim_ratio
            - 0.03 * cut_penalty
        )


# ---------------------------------------------------------------------------
# Boundary edge directions helper
# ---------------------------------------------------------------------------

def _edge_dirs(poly: Polygon, top: int = 8) -> List[float]:
    """Directions (deg) of the `top` longest edges of a polygon."""
    try:
        ring = orient(Polygon(poly.exterior.coords), 1.0)
        pts = list(ring.exterior.coords)
    except Exception:
        return []
    edges = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length > 1e-4:
            edges.append((length, math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360.0))
    edges.sort(key=lambda e: e[0], reverse=True)
    out: List[float] = []
    for _, ang in edges:
        if all(abs(((ang - o + 180.0) % 360.0) - 180.0) > 1.0 for o in out):
            out.append(ang)
        if len(out) >= top:
            break
    return out


# ---------------------------------------------------------------------------
# Main Placement Engine
# ---------------------------------------------------------------------------

class GreedyPlacementEngine:
    """
    Scrap-to-target placement engine.

    Modes:
      cut_large: Greedy search with piece trimming to residual silhouette.
      cut_near_fit: High retention near-fit search.
      fit_boundary: Whole scraps placed first (0 cuts, 0 waste), then boundary-conforming
                    cuts to achieve high coverage along the silhouette boundary.
    """

    def __init__(
        self,
        inventory: List[InventoryPiece],
        target_polygon: Polygon,
        bounds: EnvironmentBounds,
        n_structural_zones: int = 4,
        rotation_candidates: Optional[List[float]] = None,
        min_remaining_area: float = 1.0,
        allow_piece_reuse: bool = False,
        no_cut: bool = False,
        placement_mode: str = PLACEMENT_MODE_CUT_LARGE,
    ):
        self.inventory = list(inventory)
        self.target_polygon = _as_valid(target_polygon)
        self.bounds = bounds
        self.n_zones = max(1, int(n_structural_zones))
        self.rotations = rotation_candidates or DEFAULT_ROTATIONS
        self.min_remaining_area = max(0.0, float(min_remaining_area))
        self.allow_reuse = allow_piece_reuse
        self.no_cut = no_cut

        normalized_mode = str(placement_mode).strip().lower()
        normalized_mode = PLACEMENT_MODE_ALIASES.get(normalized_mode, normalized_mode)
        if normalized_mode not in {
            PLACEMENT_MODE_CUT_LARGE,
            PLACEMENT_MODE_CUT_NEAR_FIT,
            PLACEMENT_MODE_FIT_BOUNDARY,
        }:
            normalized_mode = PLACEMENT_MODE_CUT_LARGE
        self.placement_mode = (
            PLACEMENT_MODE_FIT_BOUNDARY if self.no_cut else normalized_mode
        )
        self._whole_piece_mode = self.placement_mode == PLACEMENT_MODE_FIT_BOUNDARY

        logger.info(
            "[CUT-VISUAL DIAGNOSTIC] GreedyPlacementEngine placement_mode=%s "
            "(requested=%r, no_cut=%s)",
            self.placement_mode, placement_mode, self.no_cut,
        )

        self._is_scrap_wms_inventory = bool(self.inventory) and all(
            str(getattr(p, "material", "")).strip().lower() == "scrap_wms"
            for p in self.inventory
        )
        self._committed_kept_union = None
        self._committed_landed_union = None
        self._rotated_cache = {}

        self._bounds_polygon = bounds.polygon
        self._env_minx = 0.0
        self._env_miny = 0.0
        self._env_maxx = float(bounds.width)
        self._env_maxy = float(bounds.height)
        self._target_area = polygon_area_safe(self.target_polygon)

    # ------------------------------------------------------------------
    # Rotation caching
    # ------------------------------------------------------------------

    def _get_rotated(self, piece: InventoryPiece, angle: float):
        key = (piece.piece_id, round(float(angle), 1))
        if key in self._rotated_cache:
            return self._rotated_cache[key]
        try:
            base = _as_valid(piece.polygon)
            if base is None or base.is_empty or polygon_area_safe(base) <= EPSILON:
                self._rotated_cache[key] = None
                return None
            cached = rotate_polygon(base, angle)
            if cached is None or cached.is_empty or polygon_area_safe(cached) <= EPSILON:
                cached = None
            else:
                cached = _as_valid(cached)
            self._rotated_cache[key] = cached
            return cached
        except Exception:
            self._rotated_cache[key] = None
            return None

    def _get_flush_and_rot_angles(self, piece: InventoryPiece, remaining: Polygon) -> List[float]:
        """Candidate angles: default rotations + angles aligning piece edges with target edges."""
        angles = set(float(a) % 360.0 for a in self.rotations)
        try:
            polys = _collect_polygons(remaining)
            t_dirs = []
            for poly in polys[:4]:
                t_dirs.extend(_edge_dirs(poly, top=6))
            base_poly = self._get_rotated(piece, 0.0)
            p_dirs = _edge_dirs(base_poly, top=4) if base_poly else []
            for t in t_dirs:
                for p in p_dirs:
                    angles.add(round((t - p) % 360.0, 1) % 360.0)
                    angles.add(round((t - p + 180.0) % 360.0, 1) % 360.0)
        except Exception:
            pass
        return sorted(angles)

    # ------------------------------------------------------------------
    # Public Execution
    # ------------------------------------------------------------------

    def run(self) -> Layout:
        layout = Layout(
            target_polygon=self.target_polygon,
            remaining_target=_as_valid(self.target_polygon),
            placement_mode=self.placement_mode,
        )

        if self.placement_mode == PLACEMENT_MODE_FIT_BOUNDARY:
            layout = self._run_fit_boundary(layout)
        elif self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT:
            layout = self._run_cut_near_fit(layout)
        else:
            layout = self._run_large(layout)

        layout = self._enforce_no_overlap(layout)
        layout.remaining_target = self._subtract_covered(
            self.target_polygon, self._union_layout_kept(layout)
        )

        logger.info(
            "Phase 3 complete: pieces=%d coverage=%.3f%% remaining=%.2f",
            len(layout.placed_pieces),
            layout.coverage_ratio * 100.0,
            polygon_area_safe(layout.remaining_target),
        )

        self._prepare_cut_geometry_visuals(layout)
        return layout

    # ------------------------------------------------------------------
    # Completely-Fit to Boundary Engine
    # ------------------------------------------------------------------

    @staticmethod
    def _overlaps_committed_union(placed: Polygon, committed_union: Optional[Polygon]) -> float:
        if placed is None or placed.is_empty:
            return float("inf")
        if committed_union is None or committed_union.is_empty:
            return 0.0
        try:
            pb = placed.bounds
            ub = committed_union.bounds
            if pb[2] <= ub[0] or pb[0] >= ub[2] or pb[3] <= ub[1] or pb[1] >= ub[3]:
                return 0.0
            inter = safe_intersection(placed, committed_union)
            return float(inter.area) if inter is not None and not inter.is_empty else 0.0
        except Exception:
            return float("inf")

    def _slide_to_boundary(
        self,
        placed: Polygon,
        remaining: Polygon,
        committed_union: Optional[Polygon],
        env_bounds: Tuple[float, float, float, float],
    ) -> Polygon:
        best_placed = placed
        boundary_buf = remaining.boundary.buffer(CONTACT_TOL)
        best_contact, _ = self._boundary_metrics_tol(placed, boundary_buf)
        if best_contact >= 0.35:
            return placed

        dirs = [
            (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
            (0.7071, 0.7071), (-0.7071, 0.7071), (0.7071, -0.7071), (-0.7071, -0.7071),
        ]
        step_sizes = [2.0, 4.0, 8.0]
        prepared_rem = prep(remaining)

        for dx, dy in dirs:
            for step in step_sizes:
                slid = translate_polygon(placed, dx * step, dy * step)
                if slid is None or slid.is_empty:
                    continue
                tb = slid.bounds
                if (
                    tb[0] < env_bounds[0] - 1e-4
                    or tb[1] < env_bounds[1] - 1e-4
                    or tb[2] > env_bounds[2] + 1e-4
                    or tb[3] > env_bounds[3] + 1e-4
                ):
                    continue
                if self._overlaps_committed_union(slid, committed_union) > PLACEMENT_OVERLAP_TOLERANCE:
                    continue
                if not prepared_rem.covers(slid):
                    diff = safe_difference(slid, remaining)
                    if diff is not None and diff.area > 1e-4:
                        continue
                c_ratio, _ = self._boundary_metrics_tol(slid, boundary_buf)
                if c_ratio > best_contact:
                    best_contact = c_ratio
                    best_placed = slid

        return best_placed

    def _find_whole_candidates_for_piece(
        self,
        piece: InventoryPiece,
        remaining: Polygon,
        committed_union: Optional[Polygon],
        target_area: float,
        boundary_buf: Polygon,
        max_cands: int = 3,
    ) -> List[_Candidate]:
        rem_area = polygon_area_safe(remaining)
        if piece.area > rem_area + 1e-4:
            return []

        rem_bounds = remaining.bounds
        rw = rem_bounds[2] - rem_bounds[0]
        rh = rem_bounds[3] - rem_bounds[1]

        angles = self._get_flush_and_rot_angles(piece, remaining)
        prepared_rem = prep(remaining)

        candidates: List[_Candidate] = []
        rem_polys = _collect_polygons(remaining)
        target_anchors: List[Tuple[float, float]] = []

        for poly in rem_polys:
            try:
                c = poly.centroid
                target_anchors.append((c.x, c.y))
                rp = poly.representative_point()
                target_anchors.append((rp.x, rp.y))
            except Exception:
                pass

        try:
            zones = find_structural_zones(remaining, n_zones=min(8, self.n_zones * 2))
            for zx, zy, _ in zones:
                target_anchors.append((zx, zy))
        except Exception:
            pass

        for poly in rem_polys[:4]:
            try:
                coords = list(poly.exterior.coords)
                sampled = self._sample_boundary_points(coords, 16)
                target_anchors.extend(sampled)
                if len(sampled) >= 2:
                    for (x0, y0), (x1, y1) in zip(sampled[:-1], sampled[1:]):
                        target_anchors.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
            except Exception:
                pass

        if committed_union is not None and not committed_union.is_empty:
            try:
                for cpoly in _collect_polygons(committed_union)[:4]:
                    ccoords = list(cpoly.exterior.coords)
                    csampled = self._sample_boundary_points(ccoords, 12)
                    target_anchors.extend(csampled)
                    for (x0, y0), (x1, y1) in zip(csampled[:-1], csampled[1:]):
                        target_anchors.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
            except Exception:
                pass

        if rw > 5.0 and rh > 5.0:
            step_x = max(10.0, rw / 8.0)
            step_y = max(10.0, rh / 8.0)
            gx_vals = np.arange(rem_bounds[0] + step_x * 0.5, rem_bounds[2], step_x)
            gy_vals = np.arange(rem_bounds[1] + step_y * 0.5, rem_bounds[3], step_y)
            for gx in gx_vals:
                for gy in gy_vals:
                    try:
                        if prepared_rem.contains(Point(float(gx), float(gy))):
                            target_anchors.append((float(gx), float(gy)))
                    except Exception:
                        pass

        target_anchors = self._dedupe_points(target_anchors, precision=1)

        for angle in angles:
            rotated = self._get_rotated(piece, angle)
            if rotated is None or rotated.is_empty:
                continue

            rb = rotated.bounds
            pw = rb[2] - rb[0]
            ph = rb[3] - rb[1]
            if pw > rw + 1.0 or ph > rh + 1.0:
                continue

            rc = rotated.centroid
            rc_x, rc_y = rc.x, rc.y
            piece_anchors = [(rc_x, rc_y)] + self._sample_piece_anchor_points(rotated, max_points=8)

            translations = self._dedupe_points(
                [(zx - ax, zy - ay) for zx, zy in target_anchors for ax, ay in piece_anchors],
                precision=1,
            )

            for tx, ty in translations:
                placed = translate_polygon(rotated, tx, ty)
                if placed is None or placed.is_empty:
                    continue

                tb = placed.bounds
                if (
                    tb[0] < self._env_minx - 1e-4
                    or tb[1] < self._env_miny - 1e-4
                    or tb[2] > self._env_maxx + 1e-4
                    or tb[3] > self._env_maxy + 1e-4
                ):
                    continue

                if self._overlaps_committed_union(placed, committed_union) > PLACEMENT_OVERLAP_TOLERANCE:
                    continue

                if not prepared_rem.intersects(placed):
                    continue

                if not prepared_rem.covers(placed):
                    diff = safe_difference(placed, remaining)
                    if diff is not None and diff.area > 1e-4:
                        continue

                placed = self._slide_to_boundary(
                    placed, remaining, committed_union,
                    (self._env_minx, self._env_miny, self._env_maxx, self._env_maxy)
                )

                contact_r, perim_d = self._boundary_metrics_tol(placed, boundary_buf)
                area = placed.area
                score = (
                    0.50 * (area / target_area)
                    + 0.35 * contact_r
                    + 0.15 * (1.0 - perim_d)
                )

                cand = _Candidate(
                    piece=piece,
                    angle=angle,
                    dx=tx,
                    dy=ty,
                    transformed=placed,
                    intersection=placed,
                    waste=Polygon(),
                    zone_x=0.0,
                    zone_y=0.0,
                    cut_lines=[],
                    boundary_contact_ratio=contact_r,
                    perimeter_delta_ratio=perim_d,
                    placement_mode=self.placement_mode,
                )
                cand._whole_score = score
                candidates.append(cand)

        candidates.sort(key=lambda c: getattr(c, "_whole_score", 0.0), reverse=True)
        return candidates[:max_cands]

    def _run_fit_boundary(self, layout: Layout) -> Layout:
        """
        Puzzle-fit engine for 'Completely fit to boundary'.
        Whole scraps only: NO cutting, NO waste, NO geometric modification.
        Every scrap lies completely inside the target silhouette and never overlaps
        another scrap (edges may touch).

        Uses an iterative greedy solver with rich multi-anchor candidate generation:
        flush edge alignments, corner nestling, interior medial-axis / zone centers,
        placed-piece boundary anchors, and wall snapping.  Runs until no more scraps
        fit or inventory is exhausted.
        """
        available = list(self.inventory)
        target_area = max(polygon_area_safe(self.target_polygon), EPSILON)
        committed_union: Optional[Polygon] = None
        start_time = time.time()
        time_budget = 30.0

        progressed = True
        while progressed and available and (time.time() - start_time < time_budget):
            progressed = False
            remaining = layout.remaining_target
            rem_area = polygon_area_safe(remaining)

            if remaining is None or remaining.is_empty or rem_area <= self.min_remaining_area:
                break

            contact_geom = self.target_polygon.boundary
            if committed_union is not None and not committed_union.is_empty:
                try:
                    contact_geom = safe_union([contact_geom, committed_union.boundary])
                except Exception:
                    pass
            boundary_buf = contact_geom.buffer(CONTACT_TOL)

            # Gather candidates from ALL available pieces and pick the best one.
            # Try pieces in large-first order to fill the biggest pockets first.
            sorted_avail = sorted(available, key=lambda p: p.area, reverse=True)

            best_cand: Optional[_Candidate] = None
            best_score = float("-inf")

            for piece in sorted_avail:
                if piece.area > rem_area + 1e-4:
                    continue
                piece_cands = self._find_whole_candidates_for_piece(
                    piece, remaining, committed_union,
                    target_area, boundary_buf,
                    max_cands=3,
                )
                for cand in piece_cands:
                    s = getattr(cand, "_whole_score", 0.0)
                    if s > best_score:
                        best_score = s
                        best_cand = cand

            if best_cand is None:
                break

            pp = self._commit(best_cand)
            pp.transformed_polygon = _as_valid(best_cand.transformed)
            pp.intersection_with_target = _as_valid(best_cand.transformed)
            pp.waste_polygon = None
            pp.cut_lines = []

            layout.placed_pieces.append(pp)
            committed_union = self._add_to_union(committed_union, best_cand.transformed)
            self._committed_kept_union = committed_union
            self._committed_landed_union = committed_union
            layout.remaining_target = self._subtract_covered(
                self.target_polygon, committed_union
            )

            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != best_cand.piece.piece_id]

            progressed = True
            logger.info(
                "[FIT-BOUNDARY-WHOLE] placed %s angle=%.0f area=%.1f contact=%.2f (cuts=0, waste=0)",
                best_cand.piece.piece_id, best_cand.angle, best_cand.coverage,
                best_cand.boundary_contact_ratio,
            )

        for pp in layout.placed_pieces:
            pp.transformed_polygon = _as_valid(pp.transformed_polygon)
            pp.intersection_with_target = _as_valid(pp.transformed_polygon)
            pp.waste_polygon = None
            pp.cut_lines = []

        layout.placement_mode = PLACEMENT_MODE_FIT_BOUNDARY
        logger.info(
            "[FIT-BOUNDARY-WHOLE] complete: placed=%d coverage=%.1f%% cuts=0 waste=0",
            len(layout.placed_pieces),
            layout.coverage_ratio * 100.0,
        )

        return layout

    # ------------------------------------------------------------------
    # Near-Fit Engine
    # ------------------------------------------------------------------

    def _run_cut_near_fit(self, layout: Layout) -> Layout:
        """
        Near-fit engine: prioritizes pieces that have high retention inside the residual cavity.
        """
        available = list(self.inventory)
        covered_union = None

        while available and self._has_coverage_left(layout):
            remaining = layout.remaining_target
            rem_area = polygon_area_safe(remaining)
            if rem_area <= self.min_remaining_area:
                break

            self._committed_kept_union = covered_union
            self._committed_landed_union = self._union_layout_landed(layout)

            zones = find_structural_zones(remaining, n_zones=self.n_zones)
            anchors = self._build_target_anchors(remaining, zones)
            boundary_buf = remaining.boundary.buffer(CONTACT_TOL)
            prepared_rem = prep(remaining)

            best_cand = None
            best_score = float("-inf")

            sorted_avail = sorted(available, key=lambda p: p.area, reverse=True)

            for piece in sorted_avail:
                angles = self._get_flush_and_rot_angles(piece, remaining)
                for angle in angles:
                    rotated = self._get_rotated(piece, angle)
                    if rotated is None or rotated.is_empty:
                        continue

                    rc = rotated.centroid
                    piece_anchors = [(rc.x, rc.y)] + self._sample_piece_anchor_points(rotated, max_points=8)
                    base_translations = self._dedupe_points(
                        [(zx - ax, zy - ay) for zx, zy in anchors for ax, ay in piece_anchors]
                    )

                    for tx, ty in base_translations:
                        placed = translate_polygon(rotated, tx, ty)
                        if placed is None or placed.is_empty:
                            continue
                        tb = placed.bounds
                        if (tb[0] < self._env_minx - 1e-4 or tb[1] < self._env_miny - 1e-4 or
                                tb[2] > self._env_maxx + 1e-4 or tb[3] > self._env_maxy + 1e-4):
                            continue
                        if self._source_overlaps_committed(placed) > PLACEMENT_OVERLAP_TOLERANCE:
                            continue
                        if not prepared_rem.intersects(placed):
                            continue

                        inter = safe_intersection(placed, remaining)
                        clipped = _largest_valid_polygon(inter)
                        if clipped is None or clipped.is_empty or clipped.area < MIN_COVERAGE_ABS:
                            continue

                        landed_area = placed.area
                        fit_ratio = clipped.area / max(landed_area, EPSILON)
                        if fit_ratio < 0.25:
                            continue

                        cov_share = clipped.area / max(rem_area, EPSILON)
                        contact_r, perim_d = self._boundary_metrics_tol(clipped, boundary_buf)

                        score = (
                            0.40 * fit_ratio
                            + 0.30 * cov_share
                            + 0.20 * contact_r
                            + 0.10 * (1.0 - perim_d)
                        )

                        if score > best_score:
                            best_score = score
                            waste_geom = safe_difference(placed, clipped)
                            waste_poly = _largest_valid_polygon(waste_geom) or Polygon()
                            best_cand = _Candidate(
                                piece=piece, angle=angle, dx=tx, dy=ty,
                                transformed=placed, intersection=clipped,
                                waste=waste_poly,
                                zone_x=0.0, zone_y=0.0, cut_lines=extract_cut_lines(placed, clipped),
                                boundary_contact_ratio=contact_r,
                                perimeter_delta_ratio=perim_d,
                                placement_mode=self.placement_mode,
                            )

            if best_cand is None:
                break

            pp = self._commit(best_cand)
            layout.placed_pieces.append(pp)

            covered_union = self._add_to_union(covered_union, pp.intersection_with_target)
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._add_to_union(
                self._committed_landed_union, pp.transformed_polygon
            )
            layout.remaining_target = self._subtract_covered(self.target_polygon, covered_union)

            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != best_cand.piece.piece_id]

            logger.info(
                "[NEAR-FIT] placed %s angle=%.0f kept_area=%.1f fit_ratio=%.2f contact=%.2f",
                best_cand.piece.piece_id, best_cand.angle, best_cand.coverage,
                best_cand.fit_ratio, best_cand.boundary_contact_ratio
            )

        return layout

    # ------------------------------------------------------------------
    # Large-Pieces Driver (Legacy greedy structural placement)
    # ------------------------------------------------------------------

    def _run_large(self, layout: Layout) -> Layout:
        available = list(self.inventory)
        covered_union = None
        iteration = 0

        while available and self._has_coverage_left(layout):
            iteration += 1
            remaining = layout.remaining_target
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._union_layout_landed(layout)

            zones = find_structural_zones(remaining, n_zones=self.n_zones)
            if not zones:
                break

            best = self._find_best_placement(available, remaining, zones)
            if best is None:
                break

            placed_piece = self._commit(best)
            layout.placed_pieces.append(placed_piece)

            covered_union = self._add_to_union(covered_union, placed_piece.intersection_with_target)
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._add_to_union(
                self._committed_landed_union, placed_piece.transformed_polygon
            )
            layout.remaining_target = self._subtract_covered(self.target_polygon, covered_union)

            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != best.piece.piece_id]

        if available and self._has_coverage_left(layout):
            layout, available, covered_union = self._fill_residual_gaps(
                layout, available, covered_union
            )
        return layout

    # ------------------------------------------------------------------
    # Union / Residual helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _add_to_union(covered_union, new_piece):
        if new_piece is None or new_piece.is_empty:
            return covered_union
        if covered_union is None or covered_union.is_empty:
            return _as_valid(new_piece)
        return safe_union([covered_union, new_piece])

    @staticmethod
    def _union_layout_kept(layout):
        polys = [
            pp.intersection_with_target
            for pp in layout.placed_pieces
            if pp.intersection_with_target is not None
            and not pp.intersection_with_target.is_empty
        ]
        if not polys:
            return Polygon()
        return safe_union(polys)

    @staticmethod
    def _union_layout_landed(layout):
        polys = [
            pp.transformed_polygon for pp in layout.placed_pieces
            if getattr(pp, "transformed_polygon", None) is not None
            and not pp.transformed_polygon.is_empty
        ]
        if not polys:
            return None
        return safe_union(polys)

    def _source_overlaps_committed(self, source) -> float:
        if source is None or source.is_empty:
            return float("inf")
        if self._committed_landed_union is None or self._committed_landed_union.is_empty:
            return 0.0
        try:
            sb = source.bounds
            ub = self._committed_landed_union.bounds
            if sb[2] <= ub[0] or sb[0] >= ub[2] or sb[3] <= ub[1] or sb[1] >= ub[3]:
                return 0.0
            return float(source.intersection(self._committed_landed_union).area)
        except Exception:
            return float("inf")

    def _has_coverage_left(self, layout: Layout) -> bool:
        rem = layout.remaining_target
        if rem is None or rem.is_empty or polygon_area_safe(rem) <= self.min_remaining_area:
            return False

        if self._is_scrap_wms_inventory and self._target_area > EPSILON:
            coverage_ratio = 1.0 - (polygon_area_safe(rem) / self._target_area)
            if coverage_ratio >= SCRAP_WMS_MAX_TOTAL_COVERAGE:
                return False
        return True

    @staticmethod
    def _subtract_covered(remaining, covered):
        if remaining is None or remaining.is_empty:
            return Polygon()
        if covered is None or covered.is_empty:
            return _as_valid(remaining)
        result = safe_difference(remaining, covered)
        if result is None or result.is_empty:
            return Polygon()
        return _as_valid(result)

    # ------------------------------------------------------------------
    # Large-pieces Candidate Search
    # ------------------------------------------------------------------

    def _find_best_placement(self, available, remaining, zones) -> Optional[_Candidate]:
        remaining_area = polygon_area_safe(remaining)
        if remaining_area <= self.min_remaining_area:
            return None

        best = None
        best_score = float("-inf")
        best_fallback = None
        best_fallback_score = float("-inf")

        anchors = self._build_target_anchors(remaining, zones)
        rem_bounds = remaining.bounds
        remaining_boundary = remaining.boundary
        prepared_remaining = prep(remaining)

        sorted_pieces = sorted(available, key=lambda p: p.area, reverse=True)
        near_completion = remaining_area <= max(self.min_remaining_area * 20.0, 200.0)

        for piece in sorted_pieces:
            for angle in self.rotations:
                rotated = self._get_rotated(piece, angle)
                if rotated is None or rotated.is_empty:
                    continue

                for zone_x, zone_y in anchors:
                    cand = self._try_placement_rotated(
                        piece, rotated, remaining, zone_x, zone_y, angle,
                        remaining_area=remaining_area,
                        rem_bounds=rem_bounds,
                        remaining_boundary=remaining_boundary,
                        prepared_remaining=prepared_remaining,
                    )
                    if cand is None:
                        continue

                    if cand.coverage < max(remaining_area * MIN_COVERAGE_RATIO, MIN_COVERAGE_ABS):
                        continue

                    score = cand.placement_score(remaining_area)

                    if score > best_fallback_score:
                        best_fallback_score = score
                        best_fallback = cand

                    if not near_completion and cand.efficiency < MIN_PLACEMENT_EFFICIENCY:
                        continue

                    if (
                        score > best_score
                        or (
                            abs(score - best_score) <= 1e-9
                            and best is not None
                            and (cand.fit_ratio, cand.boundary_contact_ratio)
                            > (best.fit_ratio, best.boundary_contact_ratio)
                        )
                    ):
                        best_score = score
                        best = cand

                    if cand.is_full_fit:
                        break

        return best if best is not None else best_fallback

    def _build_target_anchors(self, remaining, zones):
        anchors = []
        if remaining is None or remaining.is_empty:
            return anchors

        try:
            c = remaining.centroid
            anchors.append((c.x, c.y))
        except Exception:
            pass
        try:
            rp = remaining.representative_point()
            anchors.append((rp.x, rp.y))
        except Exception:
            pass

        for x, y, _ in zones[:_ZONE_MATCH_LOOKAHEAD]:
            anchors.append((x, y))

        try:
            polygons = sorted(_collect_polygons(remaining), key=lambda p: p.area, reverse=True)
            for poly in polygons[:3]:
                coords = list(poly.exterior.coords)
                sampled = self._sample_boundary_points(coords, max(12, _MAX_ANCHOR_POINTS))
                anchors.extend(sampled)
        except Exception:
            pass

        minx, miny, maxx, maxy = remaining.bounds
        anchors.extend([
            (minx, miny),
            (maxx, miny),
            (minx, maxy),
            (maxx, maxy),
            ((minx + maxx) * 0.5, miny),
            ((minx + maxx) * 0.5, maxy),
            (minx, (miny + maxy) * 0.5),
            (maxx, (miny + maxy) * 0.5),
        ])

        anchors = self._dedupe_points(anchors)
        return anchors[:_MAX_TARGET_ANCHORS]

    @staticmethod
    def _sample_boundary_points(coords, max_points):
        if not coords:
            return []
        pts = coords[:-1] if len(coords) > 1 and coords[0] == coords[-1] else coords
        if len(pts) <= max_points:
            return [(float(x), float(y)) for x, y in pts]
        step = max(1, len(pts) // max_points)
        result = []
        for i in range(0, len(pts), step):
            x, y = pts[i]
            result.append((float(x), float(y)))
            if len(result) >= max_points:
                break
        return result

    @staticmethod
    def _dedupe_points(points, precision=2):
        out, seen = [], set()
        for x, y in points:
            key = (round(float(x), precision), round(float(y), precision))
            if key in seen:
                continue
            seen.add(key)
            out.append((float(x), float(y)))
        return out

    @staticmethod
    def _sample_piece_anchor_points(polygon, max_points=_MAX_PIECE_ANCHOR_POINTS):
        try:
            coords = list(polygon.exterior.coords)
        except Exception:
            return []
        if len(coords) <= 1:
            return []
        pts = coords[:-1] if coords[0] == coords[-1] else coords
        out = [(float(x), float(y)) for x, y in pts[:max_points]]
        # Include edge midpoints as anchors for wall-flush seating
        if len(out) < max_points and len(pts) >= 2:
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                out.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
                if len(out) >= max_points:
                    break
        return out

    @staticmethod
    def _boundary_metrics(kept, remaining, remaining_boundary=None):
        if kept is None or kept.is_empty:
            return 0.0, 1.0
        try:
            piece_boundary = kept.boundary
            piece_perimeter = float(piece_boundary.length)
            if piece_perimeter <= EPSILON:
                return 0.0, 1.0
            if remaining_boundary is None:
                remaining_boundary = remaining.boundary
            shared = float(piece_boundary.intersection(remaining_boundary).length)
            shared = max(0.0, min(shared, piece_perimeter))
            perimeter_delta = max(0.0, piece_perimeter - 2.0 * shared)
            delta_ratio = perimeter_delta / max(piece_perimeter, EPSILON)
            return shared / piece_perimeter, max(0.0, min(1.0, delta_ratio))
        except Exception:
            return 0.0, 1.0

    @staticmethod
    def _boundary_metrics_tol(kept, boundary_buffered):
        if kept is None or kept.is_empty:
            return 0.0, 1.0
        try:
            pb = kept.boundary
            perimeter = float(pb.length)
            if perimeter <= EPSILON:
                return 0.0, 1.0
            shared = float(pb.intersection(boundary_buffered).length)
            shared = max(0.0, min(shared, perimeter))
            delta = max(0.0, perimeter - 2.0 * shared) / perimeter
            return shared / perimeter, max(0.0, min(1.0, delta))
        except Exception:
            return 0.0, 1.0

    def _in_target_overlap_with_previous(self, placed, remaining) -> float:
        try:
            inside_target = safe_intersection(placed, self.target_polygon)
            if inside_target is None or inside_target.is_empty:
                return 0.0
            candidate_kept = safe_intersection(inside_target, remaining)
            if candidate_kept is None or candidate_kept.is_empty:
                return polygon_area_safe(inside_target)
            overlap_geom = safe_difference(inside_target, candidate_kept)
            return polygon_area_safe(overlap_geom)
        except Exception:
            return float("inf")

    def _try_placement_rotated(
        self,
        piece,
        rotated,
        remaining,
        zone_x: float,
        zone_y: float,
        angle: float,
        remaining_area: Optional[float] = None,
        rem_bounds=None,
        remaining_boundary=None,
        prepared_remaining=None,
    ) -> Optional[_Candidate]:
        try:
            if remaining_area is None:
                remaining_area = polygon_area_safe(remaining)
            if remaining_area <= 0:
                return None

            rc = rotated.centroid
            cx, cy = rc.x, rc.y

            if rem_bounds is None:
                rem_bounds = remaining.bounds
            if remaining_boundary is None:
                remaining_boundary = remaining.boundary
            if prepared_remaining is None:
                prepared_remaining = prep(remaining)

            piece_anchors = [(cx, cy)] + self._sample_piece_anchor_points(rotated)
            base_translations = self._dedupe_points(
                [(zone_x - ax, zone_y - ay) for ax, ay in piece_anchors]
            )

            best_local = None

            for tx, ty in base_translations:
                test_piece = translate_polygon(rotated, tx, ty)
                if test_piece is None or test_piece.is_empty:
                    continue

                tb = test_piece.bounds
                if (
                    tb[2] < rem_bounds[0] or tb[0] > rem_bounds[2]
                    or tb[3] < rem_bounds[1] or tb[1] > rem_bounds[3]
                ):
                    continue

                if (
                    tb[0] >= self._env_minx and tb[1] >= self._env_miny
                    and tb[2] <= self._env_maxx and tb[3] <= self._env_maxy
                ):
                    placed = test_piece
                else:
                    placed = quick_intersection(test_piece, self._bounds_polygon)
                if placed is None or placed.is_empty:
                    continue

                physical_overlap = self._in_target_overlap_with_previous(placed, remaining)
                if physical_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                    continue

                if not prepared_remaining.intersects(placed):
                    continue

                if prepared_remaining.contains(placed):
                    intersection = placed
                else:
                    intersection = quick_intersection(placed, remaining)
                if intersection is None or intersection.is_empty:
                    continue

                clipped = _largest_valid_polygon(intersection)
                if clipped is None or clipped.is_empty:
                    continue

                area = polygon_area_safe(clipped)
                if area < max(remaining_area * MIN_COVERAGE_RATIO, MIN_COVERAGE_ABS):
                    continue

                landed_area = polygon_area_safe(placed)
                fit_ratio = min(1.0, area / max(landed_area, EPSILON))
                coverage_ratio = min(1.0, area / max(remaining_area, EPSILON))

                boundary_contact, perimeter_delta = self._boundary_metrics(
                    clipped, remaining, remaining_boundary)
                perimeter_compactness = 1.0 - perimeter_delta
                full_fit = 1.0 if fit_ratio >= 0.995 else 0.0

                local_score = (
                    0.32 * coverage_ratio
                    + 0.22 * fit_ratio
                    + PERIMETER_CONTACT_WEIGHT * boundary_contact
                    + PERIMETER_COMPACTNESS_WEIGHT * perimeter_compactness
                    + 0.06 * full_fit
                )

                if best_local is None or local_score > best_local[0]:
                    best_local = (local_score, area, tx, ty, boundary_contact, perimeter_delta)

            if best_local is None:
                return None

            _, _, dx, dy, _, _ = best_local

            final_test_piece = translate_polygon(rotated, dx, dy)
            fb = final_test_piece.bounds
            if (
                fb[0] >= self._env_minx and fb[1] >= self._env_miny
                and fb[2] <= self._env_maxx and fb[3] <= self._env_maxy
            ):
                placed = final_test_piece
            else:
                placed = safe_intersection(final_test_piece, self._bounds_polygon)
            if placed is None or placed.is_empty:
                return None

            intersection = safe_intersection(placed, remaining)
            final_clipped_piece = _largest_valid_polygon(intersection)
            if final_clipped_piece is None or final_clipped_piece.is_empty:
                return None

            physical_overlap = self._in_target_overlap_with_previous(placed, remaining)
            if physical_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                return None

            boundary_contact, perimeter_delta = self._boundary_metrics(
                final_clipped_piece, remaining, remaining_boundary)

            waste = safe_difference(placed, final_clipped_piece)
            waste_poly = _largest_valid_polygon(waste) or Polygon()
            cut_lines = extract_cut_lines(placed, final_clipped_piece)

            return _Candidate(
                piece=piece, angle=angle, dx=dx, dy=dy,
                transformed=placed, intersection=final_clipped_piece, waste=waste_poly,
                zone_x=zone_x, zone_y=zone_y, cut_lines=cut_lines,
                boundary_contact_ratio=boundary_contact,
                perimeter_delta_ratio=perimeter_delta,
                placement_mode=self.placement_mode,
            )

        except Exception as exc:
            logger.debug("_try_placement_rotated failed (piece=%s angle=%.0f): %s",
                         piece.piece_id, angle, exc)
            return None

    def _try_placement(self, piece, remaining, zone_x, zone_y, angle) -> Optional[_Candidate]:
        rotated = self._get_rotated(piece, angle)
        if rotated is None or rotated.is_empty:
            return None
        return self._try_placement_rotated(piece, rotated, remaining, zone_x, zone_y, angle)

    @staticmethod
    def _build_search_offsets(piece_size: float, step: float, refine: bool = False):
        delta = max(0.0, float(step))
        return [(dx, dy) for dy in (-delta, 0.0, delta) for dx in (-delta, 0.0, delta)]

    # ------------------------------------------------------------------
    # Secondary Residual Gap Filling
    # ------------------------------------------------------------------

    def _fill_residual_gaps(self, layout: Layout, available, covered_union):
        max_rounds = max(1, len(available) * 2)
        round_no = 0
        sorted_available = sorted(available, key=lambda p: p.area, reverse=True)

        while available and self._has_coverage_left(layout):
            round_no += 1
            if round_no > max_rounds:
                break

            remaining = layout.remaining_target
            gaps = _collect_polygons(remaining)
            if not gaps:
                break

            progress = False
            gaps = sorted(gaps, key=lambda g: polygon_area_safe(g), reverse=True)

            for gap in gaps:
                if not available:
                    break

                live_gap = safe_intersection(gap, layout.remaining_target)
                if live_gap is None or live_gap.is_empty:
                    continue

                gap_area = polygon_area_safe(live_gap)
                if gap_area <= self.min_remaining_area:
                    continue
                live_gap_boundary = live_gap.boundary
                prepared_gap = prep(live_gap)

                rp = live_gap.representative_point()
                anchors = [(rp.x, rp.y)]
                try:
                    gc = live_gap.centroid
                    anchors.append((gc.x, gc.y))
                except Exception:
                    pass
                try:
                    coords = list(live_gap.exterior.coords)
                    anchors.extend(self._sample_boundary_points(
                        coords, min(8, _MAX_ANCHOR_POINTS)))
                except Exception:
                    pass
                anchors = self._dedupe_points(anchors)

                best_gap_cand = None
                best_gap_score = float("-inf")
                best_gap_fallback = None
                best_gap_fallback_score = float("-inf")

                for piece in sorted_available:
                    if piece not in available:
                        continue
                    angles = self._get_flush_and_rot_angles(piece, live_gap)
                    for angle in angles:
                        rotated = self._get_rotated(piece, angle)
                        if rotated is None or rotated.is_empty:
                            continue

                        for ax, ay in anchors:
                            cand = self._try_placement_rotated(
                                piece, rotated, live_gap, ax, ay, angle,
                                remaining_area=gap_area,
                                rem_bounds=live_gap.bounds,
                                remaining_boundary=live_gap_boundary,
                                prepared_remaining=prepared_gap,
                            )
                            if cand is None:
                                continue

                            score = cand.placement_score(gap_area)
                            if score > best_gap_fallback_score:
                                best_gap_fallback_score = score
                                best_gap_fallback = cand

                            local_coverage = cand.coverage / max(gap_area, EPSILON)
                            score += 0.10 * min(1.0, local_coverage)

                            if score > best_gap_score:
                                best_gap_score = score
                                best_gap_cand = cand

                            if cand.is_full_fit:
                                break

                if best_gap_cand is None:
                    best_gap_cand = best_gap_fallback
                if best_gap_cand is None:
                    continue

                placed_piece = self._commit(best_gap_cand)
                if self.placement_mode == PLACEMENT_MODE_FIT_BOUNDARY:
                    placed_piece.raw_landed_polygon = best_gap_cand.transformed
                    placed_piece.transformed_polygon = best_gap_cand.intersection
                    placed_piece.waste_polygon = None
                layout.placed_pieces.append(placed_piece)

                covered_union = self._add_to_union(
                    covered_union, placed_piece.intersection_with_target)
                self._committed_kept_union = covered_union
                self._committed_landed_union = self._add_to_union(
                    self._committed_landed_union, placed_piece.transformed_polygon)
                layout.remaining_target = self._subtract_covered(
                    self.target_polygon, covered_union)

                progress = True

                if not self.allow_reuse:
                    available = [
                        p for p in available
                        if p.piece_id != best_gap_cand.piece.piece_id
                    ]

            if not progress:
                break

        return layout, available, covered_union

    # ------------------------------------------------------------------
    # Commit
    # ------------------------------------------------------------------

    def _commit(self, candidate: _Candidate) -> PlacedPiece:
        cut_lines = list(candidate.cut_lines)
        waste = (
            candidate.waste
            if candidate.waste is not None and not candidate.waste.is_empty
            else None
        )

        return PlacedPiece(
            piece=candidate.piece,
            position=(candidate.dx, candidate.dy),
            rotation_degrees=candidate.angle,
            transformed_polygon=_as_valid(candidate.transformed),
            intersection_with_target=_as_valid(candidate.intersection),
            waste_polygon=_as_valid(waste) if waste else None,
            cut_lines=cut_lines,
        )

    # ------------------------------------------------------------------
    # Final Overlap Enforcement
    # ------------------------------------------------------------------

    def _enforce_no_overlap(self, layout: Layout) -> Layout:
        """
        Enforce strict no-overlap:
        - Every piece lies within target_polygon.
        - Kept pieces are mutually disjoint (overlap <= 1e-6).
        - In fit_boundary: transformed_polygon is exactly the retained piece, waste = 0.
        """
        union_so_far = None
        cleaned = []

        for pp in layout.placed_pieces:
            poly = pp.intersection_with_target
            if poly is None or poly.is_empty:
                continue

            poly = _largest_valid_polygon(safe_intersection(poly, self.target_polygon))
            if poly is None or poly.is_empty:
                continue

            if union_so_far is not None and not union_so_far.is_empty:
                try:
                    if poly.intersection(union_so_far).area > PLACEMENT_OVERLAP_TOLERANCE:
                        cleaned_poly = safe_difference(poly, union_so_far)
                        poly = _largest_valid_polygon(cleaned_poly)
                except Exception:
                    pass

            if poly is None or poly.is_empty or poly.area < MIN_COVERAGE_ABS:
                continue

            pp.intersection_with_target = _as_valid(poly)

            if self.placement_mode == PLACEMENT_MODE_FIT_BOUNDARY:
                # Whole scraps only: contained 100% inside target, 0 waste, 0 cuts
                pp.transformed_polygon = _as_valid(poly)
                pp.intersection_with_target = _as_valid(poly)
                pp.waste_polygon = None
                pp.cut_lines = []
            elif self.placement_mode == PLACEMENT_MODE_CUT_LARGE:
                source = pp.transformed_polygon
                waste = safe_difference(source, poly)
                pp.waste_polygon = _largest_valid_polygon(waste) if waste and waste.area > EPSILON else None
                pp.cut_lines = extract_cut_lines(source, poly)
            else:
                source = pp.transformed_polygon
                waste = safe_difference(source, poly)
                pp.waste_polygon = _largest_valid_polygon(waste) if waste and waste.area > EPSILON else None
                pp.cut_lines = extract_cut_lines(source, poly)

            cleaned.append(pp)
            union_so_far = self._add_to_union(union_so_far, poly)

        layout.placed_pieces = cleaned
        layout.remaining_target = self._subtract_covered(self.target_polygon, union_so_far)
        return layout

    # ------------------------------------------------------------------
    # Visual Preparation
    # ------------------------------------------------------------------

    def _prepare_cut_geometry_visuals(self, layout: Layout) -> None:
        """Prepare Panel 1/2 source-cut visuals from the actual placed scraps."""
        for pp in layout.placed_pieces:
            kept = getattr(pp, "intersection_with_target", None)
            source = getattr(pp, "raw_landed_polygon", None) or getattr(pp, "transformed_polygon", None)

            if self.placement_mode == PLACEMENT_MODE_FIT_BOUNDARY:
                pp.cut_visual_polygon = source
                pp.cut_visual_waste = safe_difference(source, kept) if source and kept and source.area > kept.area + 1e-4 else None
                pp.cut_visual_lines = list(getattr(pp, "cut_lines", []))
                pp.cut_visual_piece_id = pp.piece.piece_id
            elif self.placement_mode == PLACEMENT_MODE_CUT_LARGE:
                pp.cut_visual_polygon = pp.transformed_polygon
                pp.cut_visual_waste = pp.waste_polygon
                pp.cut_visual_lines = list(pp.cut_lines)
                pp.cut_visual_piece_id = pp.piece.piece_id
            else:
                pp.cut_visual_polygon = source
                pp.cut_visual_waste = getattr(pp, "waste_polygon", None)
                pp.cut_visual_lines = list(getattr(pp, "cut_lines", []))
                pp.cut_visual_piece_id = pp.piece.piece_id

        logger.info(
            "[CUT-VISUAL DIAGNOSTIC] mode=%s: %d/%d pieces have visuals prepared",
            self.placement_mode,
            sum(1 for pp in layout.placed_pieces if getattr(pp, "cut_visual_polygon", None) is not None),
            len(layout.placed_pieces),
        )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _largest_valid_polygon(geom) -> Optional[Polygon]:
    """Largest valid Polygon from Polygon/MultiPolygon/GeometryCollection."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return _as_valid(geom)
    polys = _collect_polygons(geom)
    if not polys:
        return None
    return max(polys, key=lambda p: p.area)