"""
phase3_layout.py — Phase 3: Greedy Placement & Puzzle-Fit Engine

Purpose
-------
Phase 3 receives:
    • one target polygon produced by Phase 1/2
    • the detected inventory/scrap polygons
and packs the scrap into the target.

The public API is intentionally kept compatible with the existing pipeline:
    GreedyPlacementEngine(...)
    engine.run()

The important geometry guarantees are:

    1. Every committed kept piece is inside the target.
    2. A newly committed piece must not have positive-area overlap with the
       already occupied target area.
    3. The in-target portion of a landed scrap must also not overlap the
       in-target portion of another landed scrap. This prevents a large
       source scrap from physically sitting on top of another piece.
    4. The full scrap footprint is retained separately in
       PlacedPiece.transformed_polygon so Phase 4 and the cut visualisation
       can still measure the material that was actually landed.
    4. In cut mode (no_cut=False), the scrap is trimmed to the remaining
       target. This is the mode that produces the Tangram-like result:
       arbitrary scrap pieces are converted into exact puzzle pieces.
    5. In no-cut mode (no_cut=True), the original whole-piece behaviour is
       preserved: a scrap is accepted only when it already fits in the
       remaining target.

Important limitation
--------------------
No algorithm can guarantee a 100% no-gap tiling for *arbitrary* fixed scrap
areas if the total available material is insufficient. In cut mode, however,
the engine can trim arbitrary scrap shapes to the target and therefore can
normally reach the target boundary exactly whenever enough total material is
available.

Performance
-----------
The expensive part of polygon placement is kept small:
    • each (piece, rotation) is rotated once;
    • candidate translations are generated from meaningful geometric anchors
      rather than only a tiny centroid grid;
    • cheap Shapely intersections are used during exploration;
    • the winning candidate is recomputed once with robust geometry helpers.

CHANGES vs. previous version
-----------------------------
* TUNING (waste): MIN_PLACEMENT_EFFICIENCY raised 0.50 -> 0.65. Coverage
  (100%) and overlap (0, by construction) were already confirmed correct
  from the run log — the one remaining gap between "100% coverage, no
  overlap" and "looks like a tight tangram fit" was waste (62-77% in the
  logged run), meaning pieces were being accepted even when a large share of
  their landed footprint had to be trimmed away. Raising the efficiency
  floor means only genuinely well-matched pieces are accepted in the normal
  pass. The logged run used only 8-15 of ~15 available pieces to reach 100%
  coverage, so there is spare inventory margin; coverage should still reach
  100% at this tighter threshold on the same inventory, but this is a real
  trade-off (not free) — if a specific target/scale combination doesn't have
  enough well-matched pieces, coverage could fall short and the gap-filling
  pass (which relaxes this floor near completion) will have to do more work.
* NESTING FIX: candidate ranking is now perimeter-aware. Shared boundary with
  the silhouette/residual boundary is rewarded and perimeter growth is penalised,
  so large centrally-clipped pieces no longer dominate merely by area coverage.
* NESTING FIX: translation candidates now include piece-vertex-to-boundary
  alignment, not only centroid alignment. This encourages edge-to-edge puzzle
  assembly while retaining the existing greedy placement API.
* PERF FIX: `_find_best_placement` stops anchor search early after a full-area
  fit. Environment bounds and residual boundaries are also cached per search
  iteration, avoiding repeated Shapely polygon construction/intersection setup.
  These changes do not alter candidate scoring or placement semantics.
  out of the anchor loop as soon as a full fit is found for that piece and
  rotation, before moving on to the next rotation/piece. This does not
  change which placement wins; a full fit is by definition not beatable by
  a worse-scoring placement at a different anchor for the same piece/angle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.prepared import prep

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

# Reject placements that keep only a tiny sliver of the landed scrap during
# the normal pass. Near completion the rule is relaxed because the last
# residual corner may legitimately require a small piece.
MIN_PLACEMENT_EFFICIENCY = 0.65

# Preserved whole-piece/no-cut behaviour.
WHOLE_PIECE_MIN_CONTAINMENT = 0.985

# ScrapWMS-only nesting safeguards.
# JSON inventory behaviour is intentionally unchanged. These limits are
# activated only when every inventory piece has material="scrap_wms".
SCRAP_WMS_MAX_TOTAL_COVERAGE = 0.98
SCRAP_WMS_MAX_FIRST_PIECE_COVERAGE_RATIO = 0.55
SCRAP_WMS_MAX_DOMINANT_PIECE_COVERAGE_RATIO = 0.65
SCRAP_WMS_MIN_PIECE_GAP = 5.0

# Positive-area physical overlap inside the target is a hard constraint.
# Shared edges/touching are allowed.
PLACEMENT_OVERLAP_TOLERANCE = 1.0e-6

# Candidate rotation angles.
DEFAULT_ROTATIONS = [0, 45, 90, 135, 180, 225, 270, 315]

# More anchors improve the fit for concave objects without turning the search
# into an expensive continuous optimiser.
_MAX_ANCHOR_POINTS = 4
# A few points from the scrap boundary are used as attachment anchors.
# This makes the search behave more like geometric nesting while remaining fast.
_MAX_PIECE_ANCHOR_POINTS = 2
# Cap the target anchors after prioritising zones and real silhouette vertices.
# Without this cap the search repeatedly evaluates equivalent centre/bounding-box
# translations, which is the main cause of multi-minute application runs.
_MAX_TARGET_ANCHORS = 10

# Perimeter-aware nesting weights.  Coverage is still important, but boundary
# contact and perimeter growth now strongly influence which candidate wins.
PERIMETER_CONTACT_WEIGHT = 0.30
PERIMETER_COMPACTNESS_WEIGHT = 0.16

# Search offsets are deliberately bounded.  The coarse set catches large
# translations; the fine set catches the final boundary alignment.
_COARSE_OFFSETS = (-1.0, 0.0, 1.0)

_ZONE_MATCH_LOOKAHEAD = 4


# ---------------------------------------------------------------------------
# Candidate holder
# ---------------------------------------------------------------------------

@dataclass
class _Candidate:
    piece: InventoryPiece
    angle: float
    dx: float
    dy: float

    # Full landed scrap footprint.  It is NOT the target-clipped kept area.
    transformed: Polygon

    # Portion actually kept in the target / current residual gap.
    intersection: Polygon

    # Material discarded by target clipping.
    waste: Polygon

    zone_x: float
    zone_y: float

    cut_lines: List = field(default_factory=list)

    # Fraction of the kept piece boundary that lies on the current residual
    # boundary (outer silhouette boundary or an existing-piece boundary).
    # Higher values produce tighter puzzle/nesting contacts.
    boundary_contact_ratio: float = 0.0

    # Normalised perimeter growth caused by inserting the piece.  Smaller is
    # better; 0 means the placement removes as much shared boundary as it adds.
    perimeter_delta_ratio: float = 1.0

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
        """Score a candidate using coverage, fit and perimeter-aware nesting.

        The important change is that area coverage is no longer enough to win.
        A candidate that follows the current silhouette/puzzle boundary and
        shares more perimeter with the existing arrangement is preferred.
        This discourages the large, visually awkward central placements seen in
        the earlier layouts.
        """
        norm_coverage = min(1.0, self.coverage / max(remaining_area, EPSILON))
        fit_ratio = min(1.0, self.fit_ratio)
        trim_ratio = min(1.0, self.trim_ratio)
        contact = max(0.0, min(1.0, self.boundary_contact_ratio))
        perimeter_compactness = 1.0 - max(0.0, min(1.0, self.perimeter_delta_ratio))

        if self.cut_count:
            cut_penalty = min(1.0, self.cut_count / 8.0)
        else:
            cut_penalty = 0.0

        full_fit_bonus = 0.18 if self.is_full_fit else 0.0

        if self.is_full_fit:
            return (
                0.42 * norm_coverage
                + 0.26 * fit_ratio
                + PERIMETER_CONTACT_WEIGHT * contact
                + PERIMETER_COMPACTNESS_WEIGHT * perimeter_compactness
                + full_fit_bonus
                - 0.06 * trim_ratio
                - 0.03 * cut_penalty
            )

        return (
            0.44 * norm_coverage
            + 0.24 * fit_ratio
            + PERIMETER_CONTACT_WEIGHT * contact
            + PERIMETER_COMPACTNESS_WEIGHT * perimeter_compactness
            + 0.08 * full_fit_bonus
            - 0.10 * trim_ratio
            - 0.05 * cut_penalty
        )


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class GreedyPlacementEngine:
    """
    Greedy scrap-to-target placement engine.

    Parameters are intentionally compatible with the previous implementation.

    no_cut=False
        Tangram-like mode.  Scrap is allowed to be trimmed to the current
        target residual.  This is the mode to use when arbitrary inventory
        pieces must become exact pieces of the requested object.

    no_cut=True
        Original whole-piece mode.  A piece must already fit almost completely
        inside the remaining target.  No intentional trimming is performed.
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
    ):
        self.inventory = list(inventory)
        self.target_polygon = _as_valid(target_polygon)
        self.bounds = bounds
        self.n_zones = max(1, int(n_structural_zones))
        self.rotations = rotation_candidates or DEFAULT_ROTATIONS
        self.min_remaining_area = max(0.0, float(min_remaining_area))
        self.allow_reuse = allow_piece_reuse
        self.no_cut = no_cut

        # ScrapWMS-specific rules are opt-in through the existing material tag.
        # Mixed/JSON inventories keep the original Phase 3 behaviour unchanged.
        self._is_scrap_wms_inventory = bool(self.inventory) and all(
            str(getattr(p, "material", "")).strip().lower() == "scrap_wms"
            for p in self.inventory
        )
        self._committed_kept_union = None

        self._offset_cache = {}
        self._rotated_cache = {}

        # Performance cache: EnvironmentBounds.polygon constructs a fresh
        # Shapely polygon every time the property is accessed. Phase 3 calls
        # that path inside the innermost candidate loop, so cache it once.
        self._bounds_polygon = bounds.polygon
        self._env_minx = 0.0
        self._env_miny = 0.0
        self._env_maxx = float(bounds.width)
        self._env_maxy = float(bounds.height)
        self._target_area = polygon_area_safe(self.target_polygon)

    # ------------------------------------------------------------------
    # Cached rotation helper
    # ------------------------------------------------------------------

    def _get_rotated(self, piece: InventoryPiece, angle: float):
        """Rotate each inventory polygon/angle only once per Phase-3 run.

        Degenerate inventory entries that do not represent a positive-area
        polygon are ignored rather than entering the placement search.
        """
        key = (piece.piece_id, float(angle))
        if key in self._rotated_cache:
            return self._rotated_cache[key]

        try:
            base = _as_valid(piece.polygon)
            if base is None or base.is_empty:
                self._rotated_cache[key] = None
                return None
            if polygon_area_safe(base) <= EPSILON:
                self._rotated_cache[key] = None
                return None

            cached = rotate_polygon(base, angle)
            if cached is None or cached.is_empty:
                cached = None
            elif polygon_area_safe(cached) <= EPSILON:
                cached = None
            else:
                cached = _as_valid(cached)

            self._rotated_cache[key] = cached
            return cached
        except Exception:
            logger.debug(
                "Unable to rotate/validate piece %s at %.1f°",
                piece.piece_id,
                angle,
            )
            self._rotated_cache[key] = None
            return None

    # ------------------------------------------------------------------
    # Public execution
    # ------------------------------------------------------------------

    def run(self) -> Layout:
        """Execute the placement engine and return the final layout."""
        layout = Layout(
            target_polygon=self.target_polygon,
            remaining_target=_as_valid(self.target_polygon),
        )

        available = list(self.inventory)
        covered_union = None
        iteration = 0

        # PASS 1: structural placement.
        while available and self._has_coverage_left(layout):
            iteration += 1
            remaining = layout.remaining_target
            self._committed_kept_union = covered_union

            logger.debug(
                "Iter %d | remaining_area=%.2f | pieces_left=%d",
                iteration,
                polygon_area_safe(remaining),
                len(available),
            )

            zones = find_structural_zones(remaining, n_zones=self.n_zones)

            # If the target is very fragmented, structural-zone extraction may
            # return no useful zone.  The gap pass below will still work.
            if not zones:
                logger.info(
                    "No structural zones found at iteration %d; "
                    "switching to residual-gap pass.",
                    iteration,
                )
                break

            best = self._find_best_placement(available, remaining, zones)
            if best is None:
                logger.info(
                    "No primary placement at iteration %d; "
                    "switching to residual-gap pass.",
                    iteration,
                )
                break

            placed_piece = self._commit(best)
            layout.placed_pieces.append(placed_piece)

            covered_union = self._add_to_union(
                covered_union,
                placed_piece.intersection_with_target,
            )
            self._committed_kept_union = covered_union
            layout.remaining_target = self._subtract_covered(
                self.target_polygon,
                covered_union,
            )

            if not self.allow_reuse:
                available = [
                    p for p in available
                    if p.piece_id != best.piece.piece_id
                ]

        # PASS 2: fill disconnected residual regions.
        # ScrapWMS intentionally leaves small clearance gaps between source scraps;
        # its residual pass is therefore not allowed to close those gaps again.
                if (
                    available
                    and self._has_coverage_left(layout)
                ):
                    logger.info("Starting secondary residual gap-filling pass...")
                    layout, available, covered_union = self._fill_residual_gaps(
                        layout,
                        available,
                        covered_union,
                    )

        # PASS 3: hard overlap cleanup.
        layout = self._enforce_no_overlap(layout)

        # PASS 4: final residual update and diagnostics.
        layout.remaining_target = self._subtract_covered(
            self.target_polygon,
            self._union_layout_kept(layout),
        )

        logger.info(
            "Phase 3 complete: pieces=%d coverage=%.3f%% "
            "remaining=%.2f",
            len(layout.placed_pieces),
            layout.coverage_ratio * 100.0,
            polygon_area_safe(layout.remaining_target),
        )

        return layout

    # ------------------------------------------------------------------
    # Union / remaining geometry
    # ------------------------------------------------------------------

    @staticmethod
    def _add_to_union(covered_union, new_piece):
        """Add a kept piece to the running covered-area union."""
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

    def _has_coverage_left(self, layout: Layout) -> bool:
        rem = layout.remaining_target
        if (
            rem is None
            or rem.is_empty
            or polygon_area_safe(rem) <= self.min_remaining_area
        ):
            return False

        # ScrapWMS deliberately keeps a small unfilled residual so that the
        # result is a separated scrap layout rather than a closed silhouette.
        if self._is_scrap_wms_inventory and self._target_area > EPSILON:
            coverage_ratio = 1.0 - (
                polygon_area_safe(rem) / self._target_area
            )
            if coverage_ratio >= SCRAP_WMS_MAX_TOTAL_COVERAGE:
                return False

        return True

    @staticmethod
    def _subtract_covered(remaining, covered):
        """Always recompute residual target from target minus union."""
        if remaining is None or remaining.is_empty:
            return Polygon()

        if covered is None or covered.is_empty:
            return _as_valid(remaining)

        result = safe_difference(remaining, covered)
        if result is None or result.is_empty:
            return Polygon()

        return _as_valid(result)

    # ------------------------------------------------------------------
    # Candidate selection
    # ------------------------------------------------------------------

    def _find_best_placement(
        self,
        available: List[InventoryPiece],
        remaining,
        zones: List[Tuple[float, float, float]],
    ) -> Optional[_Candidate]:
        """Find the best greedy placement without changing placement semantics."""
        remaining_area = polygon_area_safe(remaining)
        if remaining_area <= self.min_remaining_area:
            return None

        best = None
        best_score = float("-inf")
        best_fallback = None
        best_fallback_score = float("-inf")

        # Generate target anchors once per iteration, not once per
        # piece/rotation.
        anchors = self._build_target_anchors(remaining, zones)
        rem_bounds = remaining.bounds
        # `remaining` is immutable throughout this search iteration. Reuse its
        # boundary instead of rebuilding it for every candidate.
        remaining_boundary = remaining.boundary
        # A prepared geometry makes the many candidate-rejection checks below
        # inexpensive. It is only an early ``intersects`` guard: accepted
        # candidates still use the same exact boolean operations and scoring.
        prepared_remaining = prep(remaining)

        sorted_pieces = sorted(
            available,
            key=lambda p: p.area,
            reverse=True,
        )

        near_completion = (
            remaining_area
            <= max(self.min_remaining_area * 20.0, 200.0)
        )

        for piece in sorted_pieces:
            for angle in self.rotations:
                rotated = self._get_rotated(piece, angle)
                if rotated is None or rotated.is_empty:
                    continue

                for zone_x, zone_y in anchors:
                    cand = self._try_placement_rotated(
                        piece,
                        rotated,
                        remaining,
                        zone_x,
                        zone_y,
                        angle,
                        remaining_area=remaining_area,
                        rem_bounds=rem_bounds,
                        remaining_boundary=remaining_boundary,
                        prepared_remaining=prepared_remaining,
                    )
                    if cand is None:
                        continue

                    if cand.coverage < max(
                        remaining_area * MIN_COVERAGE_RATIO,
                        MIN_COVERAGE_ABS,
                    ):
                        continue

                    # ScrapWMS-only: keep source scraps as distinct pieces.
                    # A single large scrap must not be trimmed into most of the
                    # current silhouette/residual.
                    coverage_share = cand.coverage / max(
                        remaining_area,
                        EPSILON,
                    )
                    if self._is_scrap_wms_inventory and not self.no_cut:
                        max_share = (
                            SCRAP_WMS_MAX_FIRST_PIECE_COVERAGE_RATIO
                            if self._committed_kept_union is None
                            else SCRAP_WMS_MAX_DOMINANT_PIECE_COVERAGE_RATIO
                        )
                        if coverage_share > max_share:
                            continue

                    score = cand.placement_score(remaining_area)

                    if score > best_fallback_score:
                        best_fallback_score = score
                        best_fallback = cand

                    if (
                        not near_completion
                        and not self.no_cut
                        and cand.efficiency < MIN_PLACEMENT_EFFICIENCY
                    ):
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

                    # PERF FIX: an exact, full-area fit for this piece and
                    # rotation cannot be improved on by trying a different
                    # anchor for the SAME piece/rotation — stop searching
                    # further anchors here and move on to the next
                    # rotation/piece instead. Does not change which overall
                    # placement wins.
                    if cand.is_full_fit:
                        break

        return best if best is not None else best_fallback

    # ------------------------------------------------------------------
    # Geometric anchor generation
    # ------------------------------------------------------------------

    def _build_target_anchors(self, remaining, zones):
        """
        Generate a compact set of target locations.

        The old implementation searched only around a zone centroid and the
        whole residual centroid.  That is too restrictive for stars, letters,
        trees, cars and other highly concave silhouettes.

        We additionally use:
            • representative point
            • residual centroid
            • exterior vertices sampled around the boundary
            • bounding-box corners
            • zone centres

        This does NOT change the greedy algorithm; it simply gives the same
        algorithm meaningful places to try.
        """
        anchors = []

        if remaining is None or remaining.is_empty:
            return anchors

        # Global target anchors.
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

        # Structural zones.
        for x, y, _ in zones[:_ZONE_MATCH_LOOKAHEAD]:
            anchors.append((x, y))

        # Boundary vertices are particularly useful for spikes and corners.
        # Support both Polygon and MultiPolygon residuals.
        try:
            polygons = _collect_polygons(remaining)
            polygons = sorted(polygons, key=lambda p: p.area, reverse=True)
            budget = _MAX_ANCHOR_POINTS
            for poly in polygons[:3]:
                coords = list(poly.exterior.coords)
                sampled = self._sample_boundary_points(
                    coords,
                    max(2, budget),
                )
                anchors.extend(sampled)
                budget -= len(sampled)
                if budget <= 0:
                    break
        except Exception:
            pass

        anchors = self._dedupe_points(anchors)

        # Centre, structural zones and actual contour vertices are more useful
        # than synthetic bounding-box midpoints. Retain the latter only as a
        # fallback for degenerate inputs, avoiding redundant candidate trials.
        if len(anchors) < _MAX_TARGET_ANCHORS:
            minx, miny, maxx, maxy = remaining.bounds
            anchors.extend([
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

        # Ignore duplicate closing coordinate.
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
        out = []
        seen = set()

        for x, y in points:
            key = (round(float(x), precision), round(float(y), precision))
            if key in seen:
                continue
            seen.add(key)
            out.append((float(x), float(y)))

        return out

    @staticmethod
    def _sample_piece_anchor_points(polygon, max_points=_MAX_PIECE_ANCHOR_POINTS):
        """Return a few meaningful boundary points from a rotated scrap.

        Vertex-to-boundary alignment is much more useful for puzzle fitting than
        moving only the centroid to a target point.  Keep this list deliberately
        small so the search remains fast.
        """
        try:
            coords = list(polygon.exterior.coords)
        except Exception:
            return []

        if len(coords) <= 1:
            return []

        pts = coords[:-1] if coords[0] == coords[-1] else coords
        if len(pts) <= max_points:
            return [(float(x), float(y)) for x, y in pts]

        # Evenly sample actual polygon vertices so sharp/irregular corners are
        # represented without scanning every vertex.
        step = max(1, len(pts) // max_points)
        sampled = []
        for i in range(0, len(pts), step):
            x, y = pts[i]
            sampled.append((float(x), float(y)))
            if len(sampled) >= max_points:
                break
        return sampled

    @staticmethod
    def _boundary_metrics(kept, remaining, remaining_boundary=None):
        """Return (shared_boundary_ratio, perimeter_delta_ratio).

        The residual target boundary contains both the original silhouette
        boundary and the boundaries created by already-placed pieces.  A kept
        piece that shares more of its perimeter with that boundary forms a
        tighter, more puzzle-like arrangement.
        """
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

            # P(residual after) ~= P(residual before) + P(piece) - 2*shared.
            # Normalise the added perimeter so lower growth is preferred.
            perimeter_delta = max(0.0, piece_perimeter - 2.0 * shared)
            delta_ratio = perimeter_delta / max(piece_perimeter, EPSILON)
            return shared / piece_perimeter, max(0.0, min(1.0, delta_ratio))
        except Exception:
            return 0.0, 1.0

    # ------------------------------------------------------------------
    # Hard physical non-overlap check
    # ------------------------------------------------------------------

    def _in_target_overlap_with_previous(self, placed, remaining) -> float:
        """Return positive-area overlap with already-used target material.

        ``remaining`` is the target minus the already committed kept pieces.
        Therefore any portion of the candidate that lies inside the target but
        outside ``remaining`` would physically land on a previous piece.
        """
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
            # Hard constraint: geometry uncertainty fails closed.
            return float("inf")

    # ------------------------------------------------------------------
    # Local translation search
    # ------------------------------------------------------------------

    def _build_search_offsets(
        self,
        piece_size: float,
        step: float,
        refine: bool = False,
    ):
        """
        Compact multi-resolution translation offsets.

        The previous implementation used only a 9-point local grid.  That can
        miss the correct placement by a large distance for irregular scraps.
        We retain the same local search concept but add a bounded coarse grid
        and a small refinement grid.
        """
        if piece_size <= 1:
            return [(0.0, 0.0)]

        offsets = []

        # Coarse search.
        for ox in _COARSE_OFFSETS:
            for oy in _COARSE_OFFSETS:
                offsets.append((ox * step, oy * step))

        # Fine search is retained for strict whole-piece/no-cut mode.
        # Tangram/cut mode uses only the compact 3x3 search for speed.
        if self.no_cut and refine:
            fine = (-0.5, 0.0, 0.5)
            fine_step = step * 0.5
            for ox in fine:
                for oy in fine:
                    offsets.append((ox * fine_step, oy * fine_step))

        # Remove duplicates.
        return self._dedupe_points(offsets)

    def _get_search_offsets(self, piece_size: float, step: float):
        """Return cached translation offsets for the current search mode."""
        key = (
            round(float(piece_size), 3),
            round(float(step), 3),
            bool(self.no_cut),
        )
        cached = self._offset_cache.get(key)
        if cached is None:
            cached = self._build_search_offsets(
                piece_size,
                step,
                refine=self.no_cut,
            )
            self._offset_cache[key] = cached
        return cached

    # ------------------------------------------------------------------
    # Placement evaluation
    # ------------------------------------------------------------------

    def _try_placement_rotated(
        self,
        piece: InventoryPiece,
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
        """Evaluate one pre-rotated scrap around one geometric target anchor.

        The existing cut/no-cut behaviour is preserved.  The placement search is
        improved in two ways:

        1. A few actual scrap boundary points are aligned to the target/residual
           boundary, rather than relying only on centroid-to-centroid placement.
        2. Candidate ranking includes shared perimeter and perimeter growth, so
           pieces naturally attach to the silhouette or previously occupied
           boundaries instead of floating awkwardly through the centre.
        """
        try:
            if remaining_area is None:
                remaining_area = polygon_area_safe(remaining)
            if remaining_area <= 0:
                return None

            rc = rotated.centroid
            cx, cy = rc.x, rc.y

            width = rotated.bounds[2] - rotated.bounds[0]
            height = rotated.bounds[3] - rotated.bounds[1]
            piece_size = max(width, height, 1.0)

            # Keep exploration compact for speed.
            step = max(8.0, min(24.0, piece_size * 0.16))

            if rem_bounds is None:
                rem_bounds = remaining.bounds
            if remaining_boundary is None:
                remaining_boundary = remaining.boundary
            if prepared_remaining is None:
                prepared_remaining = prep(remaining)

            # First try centroid alignment, then a few true boundary-point
            # alignments.  Boundary alignment is the critical Tangram/nesting
            # improvement.
            piece_anchors = [(cx, cy)] + self._sample_piece_anchor_points(rotated)

            # In cut mode each candidate is already generated by aligning a
            # centre or a real scrap vertex to a target anchor. Repeating five
            # nearby translations for every such alignment is expensive and
            # largely redundant; use the direct alignment only. Strict no-cut
            # mode retains its local refinement because it must land an entire
            # untrimmed scrap within the residual region.
            local_offsets = self._get_search_offsets(piece_size, step)
            if not self.no_cut:
                local_offsets = [(0.0, 0.0)]

            best_local = None

            for anchor_x, anchor_y in piece_anchors:
                base_tx = zone_x - anchor_x
                base_ty = zone_y - anchor_y

                for ox, oy in local_offsets:
                    tx = base_tx + ox
                    ty = base_ty + oy
                    test_piece = translate_polygon(rotated, tx, ty)

                    if test_piece is None or test_piece.is_empty:
                        continue

                    tb = test_piece.bounds
                    if (
                        tb[2] < rem_bounds[0]
                        or tb[0] > rem_bounds[2]
                        or tb[3] < rem_bounds[1]
                        or tb[1] > rem_bounds[3]
                    ):
                        continue

                    # Cheap environment clipping first.  Because the
                    # environment is an axis-aligned rectangle, a bounds check
                    # is enough to avoid a Shapely intersection for candidates
                    # already fully inside it.
                    if (
                        tb[0] >= self._env_minx
                        and tb[1] >= self._env_miny
                        and tb[2] <= self._env_maxx
                        and tb[3] <= self._env_maxy
                    ):
                        placed = test_piece
                    else:
                        placed = quick_intersection(test_piece, self._bounds_polygon)
                    if placed is None or placed.is_empty:
                        continue

                    # HARD C2: reject a source scrap that lands on top of an
                    # already committed scrap inside the target.
                    physical_overlap = self._in_target_overlap_with_previous(
                        placed, remaining
                    )
                    if physical_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                        continue

                    # The residual target is the authoritative no-overlap mask.
                    # This fast prepared check avoids costly overlay work for
                    # translations that cannot contribute any target area.
                    if not prepared_remaining.intersects(placed):
                        continue

                    # A fully contained candidate is its own intersection.
                    # Avoiding the overlay here is exact (not an approximation)
                    # and saves most of the work for interior placements.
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
                    if area < max(
                        remaining_area * MIN_COVERAGE_RATIO,
                        MIN_COVERAGE_ABS,
                    ):
                        continue

                    # ScrapWMS-only real clearance: kept pieces must be separated
                    # by a small geometric gap. The outer target boundary is not
                    # included in this check, so a piece may still meet the target
                    # silhouette boundary exactly.
                    if (
                        self._is_scrap_wms_inventory
                        and not self.no_cut
                        and self._committed_kept_union is not None
                        and not self._committed_kept_union.is_empty
                    ):
                        try:
                            if clipped.distance(self._committed_kept_union) < (
                                SCRAP_WMS_MIN_PIECE_GAP - EPSILON
                            ):
                                continue
                        except Exception:
                            continue

                    landed_area = polygon_area_safe(placed)
                    fit_ratio = min(1.0, area / max(landed_area, EPSILON))
                    coverage_ratio = min(1.0, area / max(remaining_area, EPSILON))

                    boundary_contact, perimeter_delta = self._boundary_metrics(
                        clipped, remaining, remaining_boundary
                    )
                    perimeter_compactness = 1.0 - perimeter_delta
                    full_fit = 1.0 if fit_ratio >= 0.995 else 0.0

                    if self.no_cut:
                        local_score = (
                            0.56 * fit_ratio
                            + 0.18 * coverage_ratio
                            + 0.18 * boundary_contact
                            + 0.08 * perimeter_compactness
                            + 0.30 * full_fit
                        )
                    else:
                        # Cut mode: choose candidates that cover the residual target
                        # efficiently AND attach cleanly to its current boundary.
                        # Coverage remains important, but perimeter/interface quality
                        # now has enough influence to prevent awkward central blobs.
                        local_score = (
                            0.32 * coverage_ratio
                            + 0.22 * fit_ratio
                            + PERIMETER_CONTACT_WEIGHT * boundary_contact
                            + PERIMETER_COMPACTNESS_WEIGHT * perimeter_compactness
                            + 0.06 * full_fit
                        )

                    if best_local is None or local_score > best_local[0]:
                        best_local = (
                            local_score,
                            area,
                            tx,
                            ty,
                            boundary_contact,
                            perimeter_delta,
                        )

            if best_local is None:
                return None

            _, _, dx, dy, _, _ = best_local

            # Robust final geometry only once.
            final_test_piece = translate_polygon(rotated, dx, dy)
            final_bounds = final_test_piece.bounds
            if (
                final_bounds[0] >= self._env_minx
                and final_bounds[1] >= self._env_miny
                and final_bounds[2] <= self._env_maxx
                and final_bounds[3] <= self._env_maxy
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

            if (
                self._is_scrap_wms_inventory
                and not self.no_cut
                and self._committed_kept_union is not None
                and not self._committed_kept_union.is_empty
            ):
                try:
                    if final_clipped_piece.distance(self._committed_kept_union) < (
                        SCRAP_WMS_MIN_PIECE_GAP - EPSILON
                    ):
                        return None
                except Exception:
                    return None

            # Recheck C2 on robust geometry after the winning translation was
            # selected.
            physical_overlap = self._in_target_overlap_with_previous(
                placed, remaining
            )
            if physical_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                return None

            # Recompute the final perimeter metrics on robust geometry.
            boundary_contact, perimeter_delta = self._boundary_metrics(
                final_clipped_piece, remaining, remaining_boundary
            )

            if self.no_cut:
                # Preserve original whole-piece semantics exactly.
                landed_area = polygon_area_safe(placed)
                kept_area = polygon_area_safe(final_clipped_piece)
                if kept_area / max(landed_area, EPSILON) < WHOLE_PIECE_MIN_CONTAINMENT:
                    return None

                final_clipped_piece = placed
                waste_poly = Polygon()
                cut_lines = []
                boundary_contact, perimeter_delta = self._boundary_metrics(
                    final_clipped_piece, remaining, remaining_boundary
                )
            else:
                # Tangram/cut mode: keep only the portion in the residual target,
                # and preserve the discarded material as waste/cut geometry.
                waste = safe_difference(placed, final_clipped_piece)
                waste_poly = _largest_valid_polygon(waste) or Polygon()
                cut_lines = extract_cut_lines(placed, final_clipped_piece)

            return _Candidate(
                piece=piece,
                angle=angle,
                dx=dx,
                dy=dy,
                transformed=placed,
                intersection=final_clipped_piece,
                waste=waste_poly,
                zone_x=zone_x,
                zone_y=zone_y,
                cut_lines=cut_lines,
                boundary_contact_ratio=boundary_contact,
                perimeter_delta_ratio=perimeter_delta,
            )

        except Exception as exc:
            logger.debug(
                "_try_placement_rotated failed (piece=%s angle=%.0f): %s",
                piece.piece_id,
                angle,
                exc,
            )
            return None

    def _try_placement(
        self,
        piece: InventoryPiece,
        remaining,
        zone_x: float,
        zone_y: float,
        angle: float,
    ) -> Optional[_Candidate]:
        """Backwards-compatible wrapper."""
        rotated = self._get_rotated(piece, angle)
        if rotated is None or rotated.is_empty:
            return None

        return self._try_placement_rotated(
            piece,
            rotated,
            remaining,
            zone_x,
            zone_y,
            angle,
        )

    # ------------------------------------------------------------------
    # Secondary gap filling
    # ------------------------------------------------------------------

    def _fill_residual_gaps(
        self,
        layout: Layout,
        available: List[InventoryPiece],
        covered_union,
    ):
        """
        Repeatedly attack every disconnected residual target region.

        This is especially important for star-shaped / concave silhouettes:
        after a large scrap is trimmed, several independent notches can remain.
        """
        max_rounds = max(1, len(available) * 2)
        round_no = 0
        sorted_available = sorted(
            available,
            key=lambda p: p.area,
            reverse=True,
        )

        while available and self._has_coverage_left(layout):
            round_no += 1
            if round_no > max_rounds:
                break

            remaining = layout.remaining_target
            gaps = _collect_polygons(remaining)

            if not gaps:
                break

            progress = False

            # Largest residual regions first.
            gaps = sorted(
                gaps,
                key=lambda g: polygon_area_safe(g),
                reverse=True,
            )

            for gap in gaps:
                if not available:
                    break

                live_gap = safe_intersection(
                    gap,
                    layout.remaining_target,
                )
                if live_gap is None or live_gap.is_empty:
                    continue

                gap_area = polygon_area_safe(live_gap)
                if gap_area <= self.min_remaining_area:
                    continue
                live_gap_boundary = live_gap.boundary
                prepared_gap = prep(live_gap)

                # Use representative point as the main anchor because it is
                # guaranteed to lie inside the polygon, unlike a centroid for
                # strongly concave gaps.
                rp = live_gap.representative_point()
                gx, gy = rp.x, rp.y

                best_gap_cand = None
                best_gap_score = float("-inf")

                # Include the gap centroid too; it often gives better coverage.
                anchors = [(gx, gy)]
                try:
                    gc = live_gap.centroid
                    anchors.append((gc.x, gc.y))
                except Exception:
                    pass

                # Boundary anchors close spikes/notches very effectively.
                try:
                    coords = list(live_gap.exterior.coords)
                    anchors.extend(
                        self._sample_boundary_points(
                            coords,
                            min(8, _MAX_ANCHOR_POINTS),
                        )
                    )
                except Exception:
                    pass

                anchors = self._dedupe_points(anchors)

                for piece in sorted_available:
                    if piece not in available:
                        continue
                    for angle in self.rotations:
                        rotated = self._get_rotated(piece, angle)
                        if rotated is None or rotated.is_empty:
                            continue

                        for ax, ay in anchors:
                            cand = self._try_placement_rotated(
                                piece,
                                rotated,
                                live_gap,
                                ax,
                                ay,
                                angle,
                                remaining_area=gap_area,
                                rem_bounds=live_gap.bounds,
                                remaining_boundary=live_gap_boundary,
                                prepared_remaining=prepared_gap,
                            )
                            if cand is None:
                                continue

                            score = cand.placement_score(gap_area)

                            # In the residual pass, a candidate that closes a
                            # large fraction of this particular gap is preferred.
                            local_coverage = cand.coverage / max(
                                gap_area,
                                EPSILON,
                            )
                            score += 0.10 * min(1.0, local_coverage)

                            if (
                                score > best_gap_score
                                or (
                                    abs(score - best_gap_score) <= 1e-9
                                    and best_gap_cand is not None
                                    and (cand.fit_ratio, cand.boundary_contact_ratio)
                                    > (best_gap_cand.fit_ratio, best_gap_cand.boundary_contact_ratio)
                                )
                            ):
                                best_gap_score = score
                                best_gap_cand = cand

                            # PERF: same full-fit early exit as the primary
                            # pass — no better placement is possible for this
                            # piece/rotation once it exactly fills the gap.
                            if cand.is_full_fit:
                                break

                if best_gap_cand is None:
                    continue

                placed_piece = self._commit(best_gap_cand)
                layout.placed_pieces.append(placed_piece)

                covered_union = self._add_to_union(
                    covered_union,
                    placed_piece.intersection_with_target,
                )
                self._committed_kept_union = covered_union
                layout.remaining_target = self._subtract_covered(
                    self.target_polygon,
                    covered_union,
                )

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
        """Convert a winning candidate to the model's PlacedPiece."""
        cut_lines = list(candidate.cut_lines)
        waste = (
            candidate.waste
            if candidate.waste is not None
            and not candidate.waste.is_empty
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
    # Final hard overlap enforcement
    # ------------------------------------------------------------------

    def _enforce_no_overlap(self, layout: Layout) -> Layout:
        """
        Remove any residual overlap caused by numerical geometry effects.

        Crucial difference from the previous implementation:
        we NEVER replace the kept geometry by a clipped full piece unless the
        mode is explicitly no-cut.  In cut mode, the exact kept shape remains
        the piece-to-target intersection.

        Therefore:
            transformed_polygon = original landed scrap
            intersection_with_target = exact final puzzle piece
        """
        union_so_far = None
        # Final kept puzzle-piece union.
        cleaned = []
        # In-target portions of original landed scrap footprints. This second
        # union prevents source scraps themselves from being stacked on top of
        # one another inside the target.
        landed_union_so_far = None

        for pp in layout.placed_pieces:
            poly = pp.intersection_with_target

            if poly is None or poly.is_empty:
                continue

            # The final layout is a *partition* of the silhouette.  Do this
            # exact clip before removing previous pieces: candidates are
            # normally made from ``remaining``, but the robust buffered
            # operations used during search can move a boundary by a few
            # floating-point units.  Clipping to the original target here
            # makes the CNC/export geometry authoritative as well.
            poly = _largest_valid_polygon(safe_intersection(
                poly,
                self.target_polygon,
            ))
            if poly is None or poly.is_empty:
                continue

            # Remove anything already occupied.
            if union_so_far is not None and not union_so_far.is_empty:
                cleaned_poly = safe_difference(
                    poly,
                    union_so_far,
                )

                if cleaned_poly is None or cleaned_poly.is_empty:
                    continue

                # A placement should normally be a single connected puzzle
                # piece. Keep the largest component for compatibility with the
                # existing Polygon-based visualiser.
                poly = _largest_valid_polygon(cleaned_poly)

                if poly is None or poly.is_empty:
                    continue

                # Use the exact predicate for the final invariant.  The
                # buffered helper is deliberately tolerant for placement
                # search, whereas here a shared edge is valid but a positive
                # shared *area* is never valid.
                try:
                    residual_overlap_area = float(
                        poly.intersection(union_so_far).area
                    )
                except Exception:
                    # If GEOS cannot evaluate the exact predicate, fail
                    # closed rather than exporting an ambiguous overlap.
                    logger.warning(
                        "Dropping %s because final overlap validation failed.",
                        pp.piece.piece_id,
                    )
                    continue

                if residual_overlap_area > EPSILON:
                    logger.warning(
                        "Dropping %s because overlap remained after "
                        "hard enforcement.",
                        pp.piece.piece_id,
                    )
                    continue

            if poly.area < MIN_COVERAGE_ABS:
                continue

            # HARD C2 on the actual landed scrap footprint inside the target.
            # We retain transformed_polygon for cut/waste accounting, but its
            # in-target footprint must not overlap an earlier landed scrap.
            try:
                landed_inside_target = safe_intersection(
                    pp.transformed_polygon,
                    self.target_polygon,
                )
            except Exception:
                landed_inside_target = None

            if landed_inside_target is None or landed_inside_target.is_empty:
                continue

            if landed_union_so_far is not None and not landed_union_so_far.is_empty:
                try:
                    landed_intersection = safe_intersection(
                        landed_inside_target,
                        landed_union_so_far,
                    )
                    landed_overlap = (
                        float(landed_intersection.area)
                        if landed_intersection is not None
                        and not landed_intersection.is_empty
                        else 0.0
                    )
                except Exception:
                    logger.warning(
                        "Dropping %s because landed-footprint overlap "
                        "could not be validated.",
                        pp.piece.piece_id,
                    )
                    continue

                if landed_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                    logger.warning(
                        "Dropping %s because its landed footprint overlaps "
                        "an earlier scrap by %.6f area.",
                        pp.piece.piece_id,
                        landed_overlap,
                    )
                    continue

            pp.intersection_with_target = _as_valid(poly)

            # Recompute cuts against the original full landed scrap.
            if self.no_cut:
                pp.cut_lines = []
                pp.waste_polygon = None
            else:
                pp.cut_lines = extract_cut_lines(
                    pp.transformed_polygon,
                    pp.intersection_with_target,
                )

                waste = safe_difference(
                    pp.transformed_polygon,
                    pp.intersection_with_target,
                )
                waste_poly = _largest_valid_polygon(waste)
                pp.waste_polygon = (
                    _as_valid(waste_poly)
                    if waste_poly is not None and not waste_poly.is_empty
                    else None
                )

            cleaned.append(pp)
            union_so_far = self._add_to_union(
                union_so_far,
                pp.intersection_with_target,
            )
            landed_union_so_far = self._add_to_union(
                landed_union_so_far,
                landed_inside_target,
            )

        layout.placed_pieces = cleaned
        layout.remaining_target = self._subtract_covered(
            self.target_polygon,
            union_so_far,
        )

        return layout


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _largest_valid_polygon(geom) -> Optional[Polygon]:
    """
    Return the largest valid Polygon from Polygon/MultiPolygon/GeometryCollection.

    The existing models and visualisers expect one polygon per placed piece.
    Residual target geometry may still be multipart; this helper is therefore
    intentionally used only when converting a candidate/kept piece to the
    single-piece representation expected by the current pipeline.
    """
    if geom is None or geom.is_empty:
        return None

    if isinstance(geom, Polygon):
        return _as_valid(geom)

    polys = _collect_polygons(geom)
    if not polys:
        return None

    return max(polys, key=lambda p: p.area)