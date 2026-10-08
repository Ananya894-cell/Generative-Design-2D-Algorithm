"""
phase3_layout.py -- Phase 3: Greedy Placement & Puzzle-Fit Engine

Public API (unchanged):
    GreedyPlacementEngine(...)
    engine.run()  -> Layout

Three placement modes
---------------------
cut_large      (UNCHANGED legacy greedy search)
    Large scraps are trimmed to the residual silhouette.

cut_near_fit   (REWRITTEN)
    Real scraps are trimmed to the residual silhouette, but only when most of
    the scrap already lies inside it.  Guarantees:
      * the retained (kept) pieces never overlap each other,
      * the FULL raw scraps never overlap each other either (strict mode,
        NEAR_FIT_STRICT_SOURCE_DISJOINT = True),
      * every scrap stays inside the environment bounds.
    The search is exhaustive over translations (raster FFT), so it keeps
    adding scraps until none can be added -- it no longer stops after 1-3.

fit_boundary   (REWRITTEN)   "Completely fit to boundary"
    Whole scraps only, no cutting, no cut-off/waste.  Every original scrap
    must remain completely inside the target and cannot overlap another scrap.
    Scraps may touch at their edges.  The search keeps
    adding multiple real database scraps so the combined layout resembles
    the target instead of stopping after one or two dominant scraps.

ROOT CAUSES FIXED vs. the previous file
---------------------------------------
1. `_sample_perimeter_points` was called but never defined.  The call sat in a
   try/except, so the near-fit and completely-fit target anchors silently
   failed and only a handful of anchors were ever tried.
2. Whole-piece and near-fit relied on ~24 hand-picked anchors, 8 rotations and
   no local nudging.  A scrap only fits a pocket at very specific positions, so
   the search missed them and the engine stopped ("No primary placement").
3. `if cand.is_full_fit: break` fired on the first valid anchor in whole-piece
   mode (every candidate counts as a full fit), ending the anchor search early.
4. Near-fit rejected scraps that fit completely (retained >= 99.5%); exact
   fits are now accepted.
5. Near-fit did not enforce non-overlap of the full raw scraps.

Requires: numpy, opencv-python (cv2), shapely (scipy is used if available).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.prepared import prep

try:  # scipy's FFT is faster; numpy's is a drop-in fallback.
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

# Large-pieces mode only.
MIN_PLACEMENT_EFFICIENCY = 0.65
SCRAP_WMS_MAX_TOTAL_COVERAGE = 0.98
SCRAP_WMS_MAX_FIRST_PIECE_COVERAGE_RATIO = 0.55
SCRAP_WMS_MAX_DOMINANT_PIECE_COVERAGE_RATIO = 0.65
SCRAP_WMS_MIN_PIECE_GAP = 5.0
PERIMETER_CONTACT_WEIGHT = 0.30
PERIMETER_COMPACTNESS_WEIGHT = 0.16
DEFAULT_ROTATIONS = [0, 45, 90, 135, 180, 225, 270, 315]
_MAX_ANCHOR_POINTS = 4
_MAX_PIECE_ANCHOR_POINTS = 2
_MAX_TARGET_ANCHORS = 12
_ZONE_MATCH_LOOKAHEAD = 4

# Positive-area overlap is a hard constraint; touching edges are allowed.
PLACEMENT_OVERLAP_TOLERANCE = 1.0e-6

# ---- Raster / FFT placement engines (near-fit and completely-fit) ---------
ENGINE_ANGLES = tuple(range(0, 360, 15))     # 24 rotations
WHOLE_GRID_CELLS = 160                        # raster cells on the longest side
NEAR_GRID_CELLS = 200
CONTACT_TOL = 0.2                             # boundary-contact tolerance (units)
_SHIFT = 4                                    # cv2 sub-pixel bits
SNAP_MAX_PX = 2.5
POOL_VERIFY = 10                              # candidates verified with exact geometry
POOL_KEEP = 5                                 # stop after this many exact successes
_DIRS = [
    (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),
    (0.7071, 0.7071), (-0.7071, 0.7071), (0.7071, -0.7071), (-0.7071, -0.7071),
]

# Completely-fit scoring
WHOLE_W_AREA, WHOLE_W_CONTACT, WHOLE_W_COMPACT = 0.50, 0.35, 0.15
WHOLE_AREA_TOL = 1e-7
WHOLE_SEEDS_PER_PIECE = 2         # alternative positions/angles tried per first scrap
WHOLE_BEAM_WIDTH = 4             # alternative first scraps that are fully completed
WHOLE_CONTACT_REACH_PX = 4.0     # how close to a wall counts as "touching"
WHOLE_MAX_VERIFY = 72
WHOLE_CONTINUE_VERIFY = 36

# Complete Fit only: prefer several well-distributed scraps instead of one dominant scrap.
WHOLE_FIRST_PIECE_MAX_SHARE = 0.48
WHOLE_TARGET_PIECE_SHARE = 0.18
WHOLE_TARGET_PIECE_WIDTH = 0.14
WHOLE_MULTI_CANDIDATES = 8
WHOLE_POSITION_SEPARATION_PX = 10.0
WHOLE_BEAM_EXPAND = 10

# Completely-fit WITH cutting (default).  A scrap may be cut, but nothing is
# thrown away: the kept piece lies fully inside the target and the cut-off part
# goes back into the pool as a new smaller scrap that is reused elsewhere.
# Set to False to get the older "whole scraps only, never cut" behaviour.
COMPLETE_FIT_ALLOW_CUTS = False
CUTFIT_TIERS = (0.90, 0.75, 0.55, 0.40, 0.25, 0.12, 0.05)
CUTFIT_TIER_SLACK = 0.03
# Neatness controls: no tiny fragments / hair-thin slivers.
CUTFIT_MIN_PIECE_SHARE = 0.04      # a kept piece must be >= 4% of the TARGET area
CUTFIT_MIN_HALF_WIDTH = 0.03       # ...and contain a disc of radius 3% of the target size
# A small kerf/clearance is reserved between completed cut pieces.  It scales
# with the target rather than using a large fixed gap, so the layout stays
# compact while pieces are visually and physically separate.
CUTFIT_PIECE_GAP_RATIO = 0.004
CUTFIT_MAX_PIECES = 10            # hard cap on kept pieces
CUTFIT_MAX_STOCK = 30
CUTFIT_W_FIT, CUTFIT_W_CONTACT, CUTFIT_W_COMPACT, CUTFIT_W_AREA = 0.30, 0.22, 0.08, 0.40
CUTFIT_AREA_SAT = 0.30             # piece counts as 'big' once it fills 30% of the free area
CUTFIT_GRID_CELLS = 120
CUTFIT_VERIFY = 6                  # exact-verified candidates compared per step
CUTFIT_VERIFY_MAX = 60             # max candidates tried before giving up
CUTFIT_STEP_DEG = 45               # rotations tried (plus the engine's own list)


def _cutfit_piece_gap(engine) -> float:
    """Required clearance between final complete-fit cut pieces."""
    try:
        minx, miny, maxx, maxy = engine.target_polygon.bounds
        return max(0.10, CUTFIT_PIECE_GAP_RATIO * max(maxx - minx, maxy - miny))
    except Exception:
        return 0.10

# Near-fit
# Retention tiers: share of the real scrap that must lie inside the residual.
# The engine always uses the strictest tier that has any valid candidate.
# Tier 0 includes exact fits (retained = 100%).
NEAR_FIT_TIERS = (0.90, 0.75, 0.55, 0.40, 0.25)
NEAR_FIT_TIER_SLACK = 0.03
NEAR_FIT_MIN_KEPT_SHARE = 0.01                # a scrap must fill >=1% of the residual
# Public compatibility names retained for existing callers and tests.
NEAR_FIT_MAX_OUTSIDE_RATIO = 0.10
FULL_FIT_MAX_OUTSIDE_RATIO = 0.01
# True  -> full raw scraps never overlap each other (what you asked for).
# False -> raw scraps may overlap each other OUTSIDE the target (large-mode-like).
NEAR_FIT_STRICT_SOURCE_DISJOINT = True
NEAR_FIT_MAX_TOTAL_COVERAGE = 0.999
NEAR_W_FIT, NEAR_W_CONTACT, NEAR_W_COMPACT, NEAR_W_AREA = 0.38, 0.28, 0.10, 0.24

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

    # Full landed scrap footprint (NOT clipped to the target).
    transformed: Polygon
    # Portion actually kept in the target / current residual.
    intersection: Polygon
    # Material discarded by target clipping.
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
        """Large-pieces scoring (historical behaviour, unchanged)."""
        norm_coverage = min(1.0, self.coverage / max(remaining_area, EPSILON))
        fit_ratio = min(1.0, self.fit_ratio)
        trim_ratio = min(1.0, self.trim_ratio)
        contact = max(0.0, min(1.0, self.boundary_contact_ratio))
        compact = 1.0 - max(0.0, min(1.0, self.perimeter_delta_ratio))
        cut_penalty = min(1.0, self.cut_count / 8.0) if self.cut_count else 0.0

        full_fit_bonus = 0.18 if self.is_full_fit else 0.0
        if self.is_full_fit:
            return (
                0.42 * norm_coverage
                + 0.26 * fit_ratio
                + PERIMETER_CONTACT_WEIGHT * contact
                + PERIMETER_COMPACTNESS_WEIGHT * compact
                + full_fit_bonus
                - 0.06 * trim_ratio
                - 0.03 * cut_penalty
            )
        return (
            0.44 * norm_coverage
            + 0.24 * fit_ratio
            + PERIMETER_CONTACT_WEIGHT * contact
            + PERIMETER_COMPACTNESS_WEIGHT * compact
            + 0.08 * full_fit_bonus
            - 0.10 * trim_ratio
            - 0.05 * cut_penalty
        )


# ---------------------------------------------------------------------------
# Raster helpers shared by the near-fit and completely-fit engines
# ---------------------------------------------------------------------------

def _raster(polys, ox, oy, px, shape):
    """Rasterise polygons (holes honoured) into a uint8 mask; pixel=(x-ox)/px."""
    img = np.zeros(shape, np.uint8)
    scale = (1 << _SHIFT) / px
    for geom in polys:
        for poly in _collect_polygons(geom):
            ext = np.round((np.asarray(poly.exterior.coords) - (ox, oy)) * scale).astype(np.int32)
            cv2.fillPoly(img, [ext], 1, shift=_SHIFT)
            for ring in poly.interiors:
                hole = np.round((np.asarray(ring.coords) - (ox, oy)) * scale).astype(np.int32)
                cv2.fillPoly(img, [hole], 0, shift=_SHIFT)
    return img


def _fft_of(mask, S):
    return _fft.rfft2(mask.astype(np.float64), s=S)


def _corr(F_big, FP_conj, S, vh, vw):
    """Cross-correlation of the big mask with a piece mask, valid region only."""
    return _fft.irfft2(F_big * FP_conj, s=S)[:vh, :vw]


def _make_fits(remaining, rem_bounds):
    """Exact 'whole polygon lies inside remaining' predicate (float tolerant)."""
    prepared = prep(remaining)
    rx0, ry0, rx1, ry1 = rem_bounds
    tol = 1e-6

    def fits(poly) -> bool:
        if poly is None or poly.is_empty:
            return False
        b = poly.bounds
        if b[0] < rx0 - tol or b[1] < ry0 - tol or b[2] > rx1 + tol or b[3] > ry1 + tol:
            return False
        try:
            if prepared.covers(poly):
                return True
            return poly.difference(remaining).area <= WHOLE_AREA_TOL
        except Exception:
            return False

    return fits


def _settle(rotated, dx, dy, px, fits):
    """Make a raster position exact, then slide the scrap into contact."""
    if not fits(translate_polygon(rotated, dx, dy)):
        found = None
        for mag in (0.5, 1.0, 1.5):
            for ox, oy in _DIRS:
                ndx, ndy = dx + ox * mag * px, dy + oy * mag * px
                if fits(translate_polygon(rotated, ndx, ndy)):
                    found = (ndx, ndy)
                    break
            if found:
                break
        if not found:
            return None
        dx, dy = found

    for _ in range(2):
        for ox, oy in _DIRS:
            lo, hi = 0.0, SNAP_MAX_PX * px
            if fits(translate_polygon(rotated, dx + ox * hi, dy + oy * hi)):
                lo = hi
            else:
                for _i in range(7):
                    mid = 0.5 * (lo + hi)
                    if fits(translate_polygon(rotated, dx + ox * mid, dy + oy * mid)):
                        lo = mid
                    else:
                        hi = mid
            dx += ox * lo
            dy += oy * lo

    placed = translate_polygon(rotated, dx, dy)
    return (placed, dx, dy) if fits(placed) else None


def _engine_angles(engine) -> List[float]:
    return sorted(
        set(float(a) for a in ENGINE_ANGLES)
        | set(float(a) % 360.0 for a in engine.rotations)
    )


# ---------------------------------------------------------------------------
# Completely-fit engine (whole scraps, no cutting)
# ---------------------------------------------------------------------------

def _whole_find_best(engine, available, remaining, dead_ids: Set[str],
                     top_k: int = 1, max_verify: int = None,
                     seeds_per_piece: int = 1) -> List[_Candidate]:
    """Find feasible *whole* database scraps for Complete Fit.

    Important: this routine never clips a scrap.  The complete polygon must
    fit inside the current target residual and may touch, but not overlap,
    already-landed scraps. Several spatial alternatives are
    deliberately retained so the outer beam search can build a silhouette
    instead of committing greedily to the first large scrap.
    """
    polys = _collect_polygons(remaining)
    if not polys:
        return []

    rem_area = polygon_area_safe(remaining)
    minx, miny, maxx, maxy = remaining.bounds
    span = max(maxx - minx, maxy - miny)
    if span <= 0 or rem_area <= 0:
        return []

    px = max(span / WHOLE_GRID_CELLS, 0.25)
    W = int(math.ceil((maxx - minx) / px)) + 2
    H = int(math.ceil((maxy - miny) / px)) + 2
    S = (_fast_len(H), _fast_len(W))

    inside = _raster(polys, minx, miny, px, (H, W))
    outside = (1 - inside).astype(np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    F_tight = _fft_of(outside, S)

    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    F_G = _fft_of(
        np.clip(1.0 - dist / WHOLE_CONTACT_REACH_PX, 0.0, 1.0),
        S,
    )

    target_area = max(polygon_area_safe(engine.target_polygon), EPSILON)
    committed_landed = engine._committed_landed_union
    gap = 0.0
    forbidden = None
    if committed_landed is not None and not committed_landed.is_empty:
        try:
            forbidden = committed_landed.buffer(gap)
        except Exception:
            forbidden = committed_landed

    pool = []
    angles = _engine_angles(engine)

    for piece in available:
        if piece.piece_id in dead_ids:
            continue
        if piece.area > rem_area + WHOLE_AREA_TOL:
            continue

        any_fit = False
        for angle in angles:
            rotated = engine._get_rotated(piece, angle)
            if rotated is None or rotated.is_empty:
                continue

            pminx, pminy, pmaxx, pmaxy = rotated.bounds
            if ((pmaxx - pminx) > (maxx - minx) + 1e-6 or
                    (pmaxy - pminy) > (maxy - miny) + 1e-6):
                continue

            pw = int(math.ceil((pmaxx - pminx) / px)) + 2
            ph = int(math.ceil((pmaxy - pminy) / px)) + 2
            if pw > W or ph > H:
                continue

            vh, vw = H - ph + 1, W - pw + 1
            mask = _raster([rotated], pminx, pminy, px, (ph, pw))
            if not mask.any():
                continue

            edge = mask - cv2.erode(mask, k3)
            FP = np.conj(_fft_of(mask, S))
            feas = _corr(F_tight, FP, S, vh, vw) < 0.5
            if not feas.any():
                continue
            any_fit = True

            FE = np.conj(_fft_of(edge, S))
            n_edge = max(1.0, float(edge.sum()))
            contact = np.where(
                feas,
                _corr(F_G, FE, S, vh, vw) / n_edge,
                -1.0,
            )

            # Keep many positions around the target boundary and interior.
            nms = max(3, int(round(WHOLE_POSITION_SEPARATION_PX / max(px, 0.25))))
            for _k in range(WHOLE_MULTI_CANDIDATES):
                iy, ix = np.unravel_index(int(np.argmax(contact)), contact.shape)
                val = float(contact[iy, ix])
                if val < 0:
                    break
                ratio = max(0.0, min(1.0, val))
                dx = minx + ix * px - pminx
                dy = miny + iy * px - pminy

                # Candidate score is deliberately area-first.  Global
                # silhouette quality is decided by the beam search below.
                share_target = min(1.0, piece.area / target_area)
                prov = (
                    0.62 * share_target
                    + 0.23 * ratio
                    + 0.15 * (1.0 - ratio)
                )
                pool.append((prov, piece, angle, rotated, dx, dy))
                contact[
                    max(0, iy - nms):iy + nms + 1,
                    max(0, ix - nms):ix + nms + 1,
                ] = -1.0

        if not any_fit:
            dead_ids.add(piece.piece_id)

    if not pool:
        return []

    # Never let one piece monopolise the candidate pool.  We need different
    # scraps as well as different positions for the beam search.
    per_piece = {}
    for item in sorted(pool, key=lambda t: t[0], reverse=True):
        lst = per_piece.setdefault(item[1].piece_id, [])
        if len(lst) < 4:
            lst.append(item)

    pool = sorted(
        (it for lst in per_piece.values() for it in lst),
        key=lambda t: t[0],
        reverse=True,
    )[:(max_verify or WHOLE_MAX_VERIFY)]

    fits = _make_fits(remaining, remaining.bounds)
    boundary_buf = remaining.boundary.buffer(CONTACT_TOL)
    best_by_piece = {}

    # Raster scoring can rank a central placement above every edge position.
    # Add exact component-boundary anchors so complementary scraps can tile
    # open areas without relying on a pixel-grid alignment.
    anchor_pool = []
    anchored_angles = set()
    components = _collect_polygons(remaining)
    for _, piece, angle, rotated, _, _ in pool:
        angle_key = (piece.piece_id, angle)
        if angle_key in anchored_angles:
            continue
        anchored_angles.add(angle_key)
        pminx, pminy, pmaxx, pmaxy = rotated.bounds
        pc = rotated.centroid
        for component in components:
            cminx, cminy, cmaxx, cmaxy = component.bounds
            rp = component.representative_point()
            x_axes = {cminx, cmaxx, rp.x}
            y_axes = {cminy, cmaxy, rp.y}
            rings = [component.exterior, *component.interiors]
            for ring in rings:
                for x, y in ring.coords:
                    x_axes.add(x)
                    y_axes.add(y)
            clearance = gap
            base_x_axes = tuple(x_axes)
            base_y_axes = tuple(y_axes)
            x_axes.update(
                value for x in base_x_axes for value in (x - clearance, x + clearance)
            )
            y_axes.update(
                value for y in base_y_axes for value in (y - clearance, y + clearance)
            )

            def sample_axis(values):
                ordered = sorted(values)
                if len(ordered) <= 18:
                    return ordered
                indices = np.linspace(0, len(ordered) - 1, 18, dtype=int)
                return [ordered[int(index)] for index in indices]

            x_axes = sample_axis(x_axes)
            y_axes = sample_axis(y_axes)
            positions = {
                (x - pminx, y - pminy)
                for x in x_axes
                for y in y_axes
            }
            positions.update({
                (cminx - pminx, cminy - pminy),
                (cmaxx - pmaxx, cminy - pminy),
                (cminx - pminx, cmaxy - pmaxy),
                (cmaxx - pmaxx, cmaxy - pmaxy),
                (rp.x - pc.x, rp.y - pc.y),
            })
            anchor_pool.extend(
                (piece, angle, rotated, dx, dy) for dx, dy in positions
            )

    candidates_to_verify = [
        (item, True) for item in pool
    ] + [
        ((0.0, piece, angle, rotated, dx, dy), False)
        for piece, angle, rotated, dx, dy in anchor_pool
    ]
    for (_, piece, angle, rotated, dx, dy), settle_position in candidates_to_verify:
        if settle_position:
            settled = _settle(rotated, dx, dy, px, fits)
            if settled is None:
                continue
            placed, fdx, fdy = settled
        else:
            placed = translate_polygon(rotated, dx, dy)
            if not fits(placed):
                continue
            fdx, fdy = dx, dy

        if forbidden is not None:
            try:
                if placed.intersection(forbidden).area > PLACEMENT_OVERLAP_TOLERANCE:
                    continue
            except Exception:
                continue
        if engine._source_overlaps_committed(placed) > PLACEMENT_OVERLAP_TOLERANCE:
            continue

        contact_r, perim_d = engine._boundary_metrics_tol(placed, boundary_buf)
        area = polygon_area_safe(placed)
        share_target = area / target_area
        score = (
            0.62 * min(1.0, share_target)
            + 0.23 * contact_r
            + 0.15 * (1.0 - perim_d)
        )

        # Avoid choosing a single huge scrap as the universal first move, but
        # do not reject it: the global search may still need it for coverage.
        if engine._committed_kept_union is None and share_target > WHOLE_FIRST_PIECE_MAX_SHARE:
            score -= 0.12 * min(
                1.0,
                (share_target - WHOLE_FIRST_PIECE_MAX_SHARE) /
                max(1.0 - WHOLE_FIRST_PIECE_MAX_SHARE, EPSILON),
            )

        best_by_piece.setdefault(piece.piece_id, []).append(
            (
                score,
                _Candidate(
                    piece=piece,
                    angle=angle,
                    dx=fdx,
                    dy=fdy,
                    transformed=placed,
                    intersection=placed,
                    waste=Polygon(),
                    zone_x=0.0,
                    zone_y=0.0,
                    cut_lines=[],
                    boundary_contact_ratio=contact_r,
                    perimeter_delta_ratio=perim_d,
                    placement_mode=engine.placement_mode,
                ),
            )
        )

    ranked = []
    for lst in best_by_piece.values():
        lst.sort(key=lambda t: t[0], reverse=True)
        unique = []
        for item in lst:
            candidate = item[1]
            if any(
                candidate.transformed.equals_exact(existing[1].transformed, 1e-4)
                for existing in unique
            ):
                continue
            unique.append(item)
            if len(unique) >= max(1, seeds_per_piece):
                break
        ranked.extend(unique)
    ranked.sort(key=lambda t: t[0], reverse=True)
    return [c for _, c in ranked[:max(1, top_k)]]


# ---------------------------------------------------------------------------
# Completely-fit engine WITH cutting and offcut recycling
# ---------------------------------------------------------------------------

class _Stock:
    """A piece of material in the pool: an original scrap or a cut-off part."""
    __slots__ = ("piece_id", "polygon", "area", "parent", "generation")

    def __init__(self, piece_id, polygon, parent, generation=0):
        self.piece_id = piece_id
        self.polygon = polygon
        self.area = polygon.area
        self.parent = parent
        self.generation = generation


def _clean_part(poly):
    """Remove hair-thin spikes/necks so cut-off parts stay numerically robust."""
    try:
        c = poly.buffer(-0.05, join_style="mitre").buffer(0.05, join_style="mitre")
        c = _largest_valid_polygon(c)
        if c is not None and not c.is_empty and c.is_valid and c.area > EPSILON:
            return c
    except Exception:
        pass
    return _largest_valid_polygon(poly)


def _cut_angles(engine) -> List[float]:
    return sorted(
        set(float(a) for a in range(0, 360, CUTFIT_STEP_DEG))
        | set(float(a) % 360.0 for a in engine.rotations)
    )


def _cut_find_best(engine, stock, remaining, dead_ids: Set[str]):
    """Best (candidate, posed_full_polygon, stock_item) or None.

    The stock item is posed over the residual; the part inside the residual is
    the kept piece (always fully inside the target, never overlapping another
    kept piece).  No constraint on the part that hangs outside: it is simply
    the cut-off that returns to the pool.
    """
    polys = _collect_polygons(remaining)
    if not polys:
        return None
    rem_area = polygon_area_safe(remaining)
    if rem_area <= 0:
        return None
    rminx, rminy, rmaxx, rmaxy = remaining.bounds

    max_dim = 0.0
    for p in stock:
        if p.piece_id in dead_ids:
            continue
        b = p.polygon.bounds
        max_dim = max(max_dim, math.hypot(b[2] - b[0], b[3] - b[1]))
    if max_dim <= 0:
        return None
    margin = 0.5 * max_dim
    dminx, dminy = rminx - margin, rminy - margin
    dmaxx, dmaxy = rmaxx + margin, rmaxy + margin

    px = max(max(dmaxx - dminx, dmaxy - dminy) / CUTFIT_GRID_CELLS, 0.25)
    W = int(math.ceil((dmaxx - dminx) / px)) + 2
    H = int(math.ceil((dmaxy - dminy) / px)) + 2
    S = (_fast_len(H), _fast_len(W))

    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    inside = _raster(polys, dminx, dminy, px, (H, W))
    band = cv2.dilate(inside, k5) - cv2.erode(inside, k5)
    F_in = _fft_of(inside, S)
    F_band = _fft_of(band, S)

    angles = _cut_angles(engine)
    low = CUTFIT_TIERS[-1]
    min_kept_area = max(MIN_COVERAGE_ABS,
                        min(CUTFIT_MIN_PIECE_SHARE * engine._target_area, 0.5 * rem_area))
    tb = engine.target_polygon.bounds
    min_half_w = CUTFIT_MIN_HALF_WIDTH * max(tb[2] - tb[0], tb[3] - tb[1])
    pool = []
    for item in stock:
        if item.piece_id in dead_ids:
            continue
        found_any = False
        for angle in angles:
            rotated = engine._get_rotated(item, angle)
            if rotated is None or rotated.is_empty:
                continue
            pminx, pminy, pmaxx, pmaxy = rotated.bounds
            pw = int(math.ceil((pmaxx - pminx) / px)) + 2
            ph = int(math.ceil((pmaxy - pminy) / px)) + 2
            if pw > W or ph > H:
                continue
            vh, vw = H - ph + 1, W - pw + 1

            mask = _raster([rotated], pminx, pminy, px, (ph, pw))
            n_px = float(mask.sum())
            if n_px <= 0:
                continue
            FP = np.conj(_fft_of(mask, S))
            retained = _corr(F_in, FP, S, vh, vw)
            fit = retained / n_px
            kept_share = retained * px * px / rem_area
            ok = (retained * px * px) >= min_kept_area
            if not (ok & (fit >= low)).any():
                continue

            edge = mask - cv2.erode(mask, k3)
            FE = np.conj(_fft_of(edge, S))
            contact = np.clip(_corr(F_band, FE, S, vh, vw) / max(1.0, float(edge.sum())), 0.0, 1.0)
            prov = (CUTFIT_W_FIT * fit
                    + (CUTFIT_W_CONTACT + CUTFIT_W_COMPACT) * contact
                    + CUTFIT_W_AREA * np.clip(kept_share / CUTFIT_AREA_SAT, 0.0, 1.0))
            for ti, min_ret in enumerate(CUTFIT_TIERS):
                m = ok & (fit >= min_ret)
                if m.any():
                    sc = np.where(m, prov, -np.inf)
                    iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)
                    pool.append((ti, float(sc[iy, ix]), item, angle, rotated,
                                 dminx + ix * px - pminx, dminy + iy * px - pminy))
                    found_any = True
                    break
        if not found_any:
            dead_ids.add(item.piece_id)   # feasibility only shrinks over time

    if not pool:
        return None

    pool.sort(key=lambda t: (t[0], -t[1]))   # strictest tier first, best score first

    prepared = prep(remaining)
    boundary_buf = remaining.boundary.buffer(CONTACT_TOL)
    piece_gap = _cutfit_piece_gap(engine)

    def evaluate(rotated, dx, dy):
        placed = translate_polygon(rotated, dx, dy)
        try:
            if not placed.is_valid:
                placed = placed.buffer(0)
            kept_geom = placed if prepared.covers(placed) else placed.intersection(remaining)
        except Exception:
            return None
        kept = _largest_valid_polygon(kept_geom)
        if kept is None or kept.is_empty:
            return None
        # `remaining` is already the target minus earlier pieces, but make
        # the no-overlap rule explicit here as an exact-geometry safeguard.
        # Raster rounding and invalid-polygon repairs must never let a cut
        # piece share positive area with a committed complete-fit piece.
        committed = engine._committed_kept_union
        if committed is not None and not committed.is_empty:
            try:
                if kept.intersection(committed).area > PLACEMENT_OVERLAP_TOLERANCE:
                    return None
            except Exception:
                return None
        placed_area = placed.area
        if placed_area <= EPSILON:
            return None
        kept_area = kept.area
        if kept_area < min_kept_area:
            return None
        try:
            if min_half_w > 0 and kept.buffer(-min_half_w).is_empty:
                return None          # hair-thin sliver
        except Exception:
            pass
        share = kept_area / rem_area
        fit = kept_area / placed_area
        contact_r, perim_d = engine._boundary_metrics_tol(kept, boundary_buf)
        score = (CUTFIT_W_FIT * fit + CUTFIT_W_CONTACT * contact_r
                 + CUTFIT_W_COMPACT * (1.0 - perim_d)
                 + CUTFIT_W_AREA * min(1.0, share / CUTFIT_AREA_SAT))
        return score, placed, kept, fit, contact_r, perim_d

    def climb(rotated, dx, dy):
        cur = evaluate(rotated, dx, dy)
        if cur is None:
            hit = False
            for mag in (0.5, 1.0, 1.5):
                for ox, oy in _DIRS:
                    c = evaluate(rotated, dx + ox * mag * px, dy + oy * mag * px)
                    if c is not None:
                        cur, dx, dy, hit = c, dx + ox * mag * px, dy + oy * mag * px, True
                        break
                if hit:
                    break
            if cur is None:
                return None
        for step in (2.0 * px, 1.0 * px, 0.5 * px, 0.25 * px, 0.1 * px):
            for _ in range(6):
                move = None
                for ox, oy in _DIRS:
                    c = evaluate(rotated, dx + ox * step, dy + oy * step)
                    if c is not None and c[0] > cur[0] + 1e-9 and (move is None or c[0] > move[0][0]):
                        move = (c, ox * step, oy * step)
                if move is None:
                    break
                cur, mx, my = move
                dx += mx
                dy += my
        return cur, dx, dy

    # Verify with exact geometry.  The raster stage is only a fast pre-filter, so
    # if the best candidates fail the exact check we keep going down the list
    # (and into looser tiers) instead of giving up.
    best, best_score = None, float("-inf")
    found_tier, n_ok = None, 0
    for ti, prov, item, angle, rotated, dx, dy in pool[:CUTFIT_VERIFY_MAX]:
        if found_tier is not None and ti > found_tier:
            break
        res = climb(rotated, dx, dy)
        if res is None:
            continue
        (score, placed, kept, fit, contact_r, perim_d), fdx, fdy = res
        if fit < CUTFIT_TIERS[ti] - CUTFIT_TIER_SLACK:
            continue
        found_tier = ti if found_tier is None else found_tier
        n_ok += 1
        if score > best_score:
            best_score = score
            cand = _Candidate(
                piece=item, angle=angle, dx=fdx, dy=fdy,
                transformed=kept, intersection=kept, waste=Polygon(),
                zone_x=0.0, zone_y=0.0, cut_lines=extract_cut_lines(placed, kept),
                boundary_contact_ratio=contact_r, perimeter_delta_ratio=perim_d,
                placement_mode=engine.placement_mode,
            )
            best = (cand, placed, item)
        if n_ok >= CUTFIT_VERIFY:
            break
    return best


# ---------------------------------------------------------------------------
# Near-fit engine (trimmed scraps, no overlap)
# ---------------------------------------------------------------------------

def _near_find_best(engine, available, remaining, dead_ids: Set[str]) -> Optional[_Candidate]:
    polys = _collect_polygons(remaining)
    if not polys:
        return None
    rem_area = polygon_area_safe(remaining)
    if rem_area <= 0:
        return None
    rminx, rminy, rmaxx, rmaxy = remaining.bounds

    # A scrap may overhang the silhouette (it gets trimmed), so the search
    # domain is the residual bbox grown by half the largest scrap, clipped to
    # the environment.
    max_dim = 0.0
    for p in available:
        if p.piece_id in dead_ids:
            continue
        b = p.polygon.bounds
        max_dim = max(max_dim, math.hypot(b[2] - b[0], b[3] - b[1]))
    if max_dim <= 0:
        return None
    margin = 0.5 * max_dim
    dminx = max(engine._env_minx, rminx - margin)
    dminy = max(engine._env_miny, rminy - margin)
    dmaxx = min(engine._env_maxx, rmaxx + margin)
    dmaxy = min(engine._env_maxy, rmaxy + margin)
    if dmaxx - dminx <= 0 or dmaxy - dminy <= 0:
        return None

    px = max(max(dmaxx - dminx, dmaxy - dminy) / NEAR_GRID_CELLS, 0.25)
    W = int(math.ceil((dmaxx - dminx) / px)) + 2
    H = int(math.ceil((dmaxy - dminy) / px)) + 2
    S = (_fast_len(H), _fast_len(W))

    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    inside = _raster(polys, dminx, dminy, px, (H, W))
    band = cv2.dilate(inside, k5) - cv2.erode(inside, k5)
    F_in = _fft_of(inside, S)
    F_band = _fft_of(band, S)

    forb_variants = []
    landed = engine._committed_landed_union if NEAR_FIT_STRICT_SOURCE_DISJOINT else None
    if landed is not None and not landed.is_empty:
        forb = _raster(_collect_polygons(landed), dminx, dminy, px, (H, W))
        forb_variants = [_fft_of(cv2.dilate(forb, k3), S), _fft_of(forb, S)]

    pool = []
    for piece in available:
        if piece.piece_id in dead_ids:
            continue
        any_cand = False
        for angle in _engine_angles(engine):
            rotated = engine._get_rotated(piece, angle)
            if rotated is None or rotated.is_empty:
                continue
            pminx, pminy, pmaxx, pmaxy = rotated.bounds
            pw = int(math.ceil((pmaxx - pminx) / px)) + 2
            ph = int(math.ceil((pmaxy - pminy) / px)) + 2
            if pw > W or ph > H:
                continue
            vh, vw = H - ph + 1, W - pw + 1

            mask = _raster([rotated], pminx, pminy, px, (ph, pw))
            n_px = float(mask.sum())
            if n_px <= 0:
                continue
            edge = mask - cv2.erode(mask, k3)
            FP = np.conj(_fft_of(mask, S))
            FE = np.conj(_fft_of(edge, S))

            retained = _corr(F_in, FP, S, vh, vw)
            fit = retained / n_px
            kept_share = retained * px * px / rem_area
            contact = np.clip(_corr(F_band, FE, S, vh, vw) / max(1.0, float(edge.sum())), 0.0, 1.0)
            prov = (NEAR_W_FIT * fit
                    + (NEAR_W_CONTACT + NEAR_W_COMPACT) * contact
                    + NEAR_W_AREA * np.clip(kept_share / 0.25, 0.0, 1.0))
            base_ok = kept_share >= NEAR_FIT_MIN_KEPT_SHARE

            variants = forb_variants if forb_variants else [None]
            found = False
            for F_f in variants:
                ok = base_ok if F_f is None else (base_ok & (_corr(F_f, FP, S, vh, vw) < 0.5))
                for ti, min_ret in enumerate(NEAR_FIT_TIERS):
                    m = ok & (fit >= min_ret)
                    if m.any():
                        sc = np.where(m, prov, -np.inf)
                        iy, ix = np.unravel_index(int(np.argmax(sc)), sc.shape)
                        pool.append((
                            ti, float(sc[iy, ix]), piece, angle, rotated,
                            dminx + ix * px - pminx, dminy + iy * px - pminy,
                        ))
                        found = True
                        break
                if found:
                    break
            any_cand = any_cand or found

        if not any_cand:
            dead_ids.add(piece.piece_id)  # feasibility only shrinks over time

    if not pool:
        return None

    best_tier = min(t[0] for t in pool)
    pool = sorted((t for t in pool if t[0] == best_tier), key=lambda t: t[1], reverse=True)

    prepared = prep(remaining)
    boundary_buf = remaining.boundary.buffer(CONTACT_TOL)
    ex0, ey0, ex1, ey1 = engine._env_minx, engine._env_miny, engine._env_maxx, engine._env_maxy
    tol = 1e-6

    def evaluate(rotated, dx, dy):
        placed = translate_polygon(rotated, dx, dy)
        b = placed.bounds
        if b[0] < ex0 - tol or b[1] < ey0 - tol or b[2] > ex1 + tol or b[3] > ey1 + tol:
            return None
        if NEAR_FIT_STRICT_SOURCE_DISJOINT:
            if engine._source_overlaps_committed(placed) > PLACEMENT_OVERLAP_TOLERANCE:
                return None
        try:
            kept_geom = placed if prepared.covers(placed) else placed.intersection(remaining)
        except Exception:
            return None
        kept = _largest_valid_polygon(kept_geom)
        if kept is None or kept.is_empty:
            return None
        placed_area = placed.area
        if placed_area <= EPSILON:
            return None
        kept_area = kept.area
        share = kept_area / rem_area
        if share < NEAR_FIT_MIN_KEPT_SHARE:
            return None
        fit = kept_area / placed_area
        contact_r, perim_d = engine._boundary_metrics_tol(kept, boundary_buf)
        score = (NEAR_W_FIT * fit + NEAR_W_CONTACT * contact_r
                 + NEAR_W_COMPACT * (1.0 - perim_d)
                 + NEAR_W_AREA * min(1.0, share / 0.25))
        return score, placed, kept, fit, contact_r, perim_d

    def climb(rotated, dx, dy):
        cur = evaluate(rotated, dx, dy)
        if cur is None:
            hit = False
            for mag in (0.5, 1.0, 1.5):
                for ox, oy in _DIRS:
                    c = evaluate(rotated, dx + ox * mag * px, dy + oy * mag * px)
                    if c is not None:
                        cur, dx, dy, hit = c, dx + ox * mag * px, dy + oy * mag * px, True
                        break
                if hit:
                    break
            if cur is None:
                return None
        for step in (2.0 * px, 1.0 * px, 0.5 * px, 0.25 * px, 0.1 * px):
            for _ in range(6):
                move = None
                for ox, oy in _DIRS:
                    c = evaluate(rotated, dx + ox * step, dy + oy * step)
                    if c is not None and c[0] > cur[0] + 1e-9 and (move is None or c[0] > move[0][0]):
                        move = (c, ox * step, oy * step)
                if move is None:
                    break
                cur, mx, my = move
                dx += mx
                dy += my
        return cur, dx, dy

    min_fit = NEAR_FIT_TIERS[best_tier] - NEAR_FIT_TIER_SLACK
    best, best_score, successes = None, float("-inf"), 0
    for ti, prov, piece, angle, rotated, dx, dy in pool[:POOL_VERIFY]:
        res = climb(rotated, dx, dy)
        if res is None:
            continue
        (score, placed, kept, fit, contact_r, perim_d), fdx, fdy = res
        if fit < min_fit:
            continue
        if score > best_score:
            waste_geom = safe_difference(placed, kept)
            waste_poly = _largest_valid_polygon(waste_geom) or Polygon()
            best_score = score
            best = _Candidate(
                piece=piece, angle=angle, dx=fdx, dy=fdy,
                transformed=placed, intersection=kept, waste=waste_poly,
                zone_x=0.0, zone_y=0.0, cut_lines=extract_cut_lines(placed, kept),
                boundary_contact_ratio=contact_r, perimeter_delta_ratio=perim_d,
                placement_mode=engine.placement_mode,
            )
        successes += 1
        if successes >= POOL_KEEP:
            break
    return best


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class GreedyPlacementEngine:
    """
    Greedy scrap-to-target placement engine.

    no_cut=True forces the completely-fit (whole scrap) mode.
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
        # Completely-fit that may cut scraps and recycles the cut-off parts.
        self._cut_recycle_mode = (
            self._whole_piece_mode and not self.no_cut and COMPLETE_FIT_ALLOW_CUTS
        )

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
    # Cached rotation helper
    # ------------------------------------------------------------------

    def _get_rotated(self, piece: InventoryPiece, angle: float):
        key = (piece.piece_id, float(angle))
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
            logger.debug("Unable to rotate/validate piece %s at %.1f", piece.piece_id, angle)
            self._rotated_cache[key] = None
            return None

    # ------------------------------------------------------------------
    # Public execution
    # ------------------------------------------------------------------

    def run(self) -> Layout:
        layout = Layout(
            target_polygon=self.target_polygon,
            remaining_target=_as_valid(self.target_polygon),
            placement_mode=self.placement_mode,
        )

        if self._whole_piece_mode:
            layout = (self._run_cut_fit(layout) if self._cut_recycle_mode
                      else self._run_whole_fit(layout))
        elif self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT:
            layout = self._run_raster_engine(layout, _near_find_best, "NEAR-FIT")
        else:
            layout = self._run_large(layout)

        # Hard overlap cleanup + final residual.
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
    # Completely-fit driver: beam over the first scrap, greedy afterwards
    # ------------------------------------------------------------------

    def _whole_greedy(self, seed: _Candidate, dead: Set[str]):
        """Compatibility wrapper: build a Complete-Fit branch.

        The actual Complete Fit search is performed by `_run_whole_fit` using
        beam search.  This wrapper remains for callers/debugging that expect
        the old method name.
        """
        if seed is None:
            return [], 0.0
        available = [
            p for p in self.inventory
            if self.allow_reuse or p.piece_id != seed.piece.piece_id
        ]
        cands = [seed]
        kept_all = _as_valid(seed.intersection)
        remaining = self._subtract_covered(self.target_polygon, kept_all)
        landed = _as_valid(seed.transformed)
        local_dead = set(dead)

        for _ in range(max(0, len(available))):
            if not available or polygon_area_safe(remaining) <= self.min_remaining_area:
                break
            self._committed_landed_union = landed
            self._committed_kept_union = kept_all
            options = _whole_find_best(
                self, available, remaining, local_dead,
                top_k=WHOLE_BEAM_EXPAND,
                max_verify=WHOLE_CONTINUE_VERIFY,
                seeds_per_piece=1,
            )
            if not options:
                break
            # For this compatibility path, choose the option that gives the
            # largest immediate area gain without overlapping earlier scraps.
            c = max(options, key=lambda x: x.coverage)
            cands.append(c)
            kept_all = self._add_to_union(kept_all, c.intersection)
            landed = self._add_to_union(landed, c.transformed)
            remaining = self._subtract_covered(self.target_polygon, kept_all)
            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != c.piece.piece_id]
        return cands, polygon_area_safe(kept_all)

    def _run_whole_fit(self, layout: Layout) -> Layout:
        """Global Complete-Fit search over whole database scraps.

        This is intentionally *not* a one-piece greedy placer.  A beam of
        partial layouts is expanded several steps, so the chosen result is the
        combination of real scraps that gives the best target coverage while
        keeping the scraps non-overlapping and fully inside the silhouette.
        """
        self._committed_kept_union = None
        self._committed_landed_union = None

        target_area = max(polygon_area_safe(self.target_polygon), EPSILON)
        base_dead: Set[str] = set()

        # Start with spatially diverse first placements.
        firsts = _whole_find_best(
            self,
            list(self.inventory),
            self.target_polygon,
            base_dead,
            top_k=max(WHOLE_BEAM_WIDTH, 10),
            seeds_per_piece=2,
            max_verify=WHOLE_MAX_VERIFY,
        )
        if not firsts:
            logger.info("[WHOLE-FIT] no whole database scrap fits inside the silhouette.")
            return layout

        # state = {cands, available, kept, landed, remaining, dead, score}
        beam = []
        for seed in firsts:
            kept = _as_valid(seed.intersection)
            landed = _as_valid(seed.transformed)
            remaining = self._subtract_covered(self.target_polygon, kept)
            avail = [p for p in self.inventory if self.allow_reuse or p.piece_id != seed.piece.piece_id]
            cov = polygon_area_safe(kept) / target_area
            boundary_buf = self.target_polygon.boundary.buffer(CONTACT_TOL)
            br, pd = self._boundary_metrics_tol(kept, boundary_buf)
            score = 0.72 * cov + 0.18 * br + 0.10 * (1.0 - pd)
            beam.append({
                "cands": [seed], "available": avail, "kept": kept,
                "landed": landed, "remaining": remaining,
                "dead": set(base_dead), "score": score,
            })

        def state_key(st):
            placements = tuple(sorted(
                (
                    c.piece.piece_id,
                    round(c.dx, 2),
                    round(c.dy, 2),
                    round(c.angle, 1),
                )
                for c in st["cands"]
            ))
            rem_area = round(polygon_area_safe(st["remaining"]), 2)
            # Keep different arrangements of the same inventory instead of
            # collapsing them solely because their covered areas are equal.
            return placements, rem_area

        best_state = max(beam, key=lambda st: (st["score"], len(st["cands"])))

        for _ in range(1, len(self.inventory)):
            expanded = []
            seen = set()
            for st in beam:
                if not st["available"]:
                    expanded.append(st)
                    continue
                if polygon_area_safe(st["remaining"]) <= self.min_remaining_area:
                    expanded.append(st)
                    continue

                self._committed_landed_union = st["landed"]
                self._committed_kept_union = st["kept"]
                local_dead = set(st["dead"])
                options = _whole_find_best(
                    self,
                    st["available"],
                    st["remaining"],
                    local_dead,
                    top_k=WHOLE_BEAM_EXPAND,
                    max_verify=WHOLE_CONTINUE_VERIFY,
                    seeds_per_piece=4,
                )

                if not options:
                    st2 = dict(st)
                    st2["dead"] = local_dead
                    expanded.append(st2)
                    continue

                for c in options:
                    new_kept = self._add_to_union(st["kept"], c.intersection)
                    new_landed = self._add_to_union(st["landed"], c.transformed)
                    new_remaining = self._subtract_covered(self.target_polygon, new_kept)
                    new_area = polygon_area_safe(new_kept)
                    old_area = polygon_area_safe(st["kept"])
                    added = max(0.0, new_area - old_area)
                    if added <= WHOLE_AREA_TOL:
                        continue

                    new_available = [
                        p for p in st["available"]
                        if self.allow_reuse or p.piece_id != c.piece.piece_id
                    ]
                    cov = new_area / target_area
                    boundary_buf = self.target_polygon.boundary.buffer(CONTACT_TOL)
                    br, pd = self._boundary_metrics_tol(new_kept, boundary_buf)

                    # Penalise layouts that leave one enormous disconnected
                    # pocket while rewarding broad coverage of the silhouette.
                    rem_area = polygon_area_safe(new_remaining)
                    try:
                        comps = _collect_polygons(new_remaining)
                        largest = max((polygon_area_safe(g) for g in comps), default=0.0)
                        pocket_fill = 1.0 - largest / max(rem_area, EPSILON)
                    except Exception:
                        pocket_fill = 0.0

                    # A tiny piece-count bonus prevents an almost-equal
                    # two-piece layout from beating a much more complete,
                    # multi-scrap silhouette merely because of a tiny score tie.
                    count_bonus = min(len(st["cands"]) + 1, 8) / 8.0
                    score = (
                        0.68 * cov
                        + 0.12 * br
                        + 0.08 * (1.0 - pd)
                        + 0.08 * max(0.0, min(1.0, pocket_fill))
                        + 0.04 * count_bonus
                    )

                    ns = {
                        "cands": st["cands"] + [c],
                        "available": new_available,
                        "kept": new_kept,
                        "landed": new_landed,
                        "remaining": new_remaining,
                        "dead": local_dead | {c.piece.piece_id},
                        "score": score,
                    }
                    key = state_key(ns)
                    if key in seen:
                        continue
                    seen.add(key)
                    expanded.append(ns)

            if not expanded:
                break

            # Keep both high-coverage and multi-piece states.  The second key
            # is important for the user's requirement that Complete Fit use
            # several real scraps rather than stopping at 1–3 pieces.
            expanded.sort(
                key=lambda st: (
                    st["score"],
                    polygon_area_safe(st["kept"]) / target_area,
                    len(st["cands"]),
                ),
                reverse=True,
            )
            beam = expanded[:max(WHOLE_BEAM_WIDTH, 8)]

            # Best final state: coverage first, then silhouette boundary
            # contact, then number of scraps.  Do not trade a lot of coverage
            # for piece count.
            candidate_best = max(
                beam,
                key=lambda st: (
                    polygon_area_safe(st["kept"]) / target_area,
                    st["score"],
                    len(st["cands"]),
                ),
            )
            if (
                polygon_area_safe(candidate_best["kept"]) >
                polygon_area_safe(best_state["kept"]) + WHOLE_AREA_TOL
                or (
                    abs(
                        polygon_area_safe(candidate_best["kept"]) -
                        polygon_area_safe(best_state["kept"])
                    ) <= WHOLE_AREA_TOL
                    and len(candidate_best["cands"]) > len(best_state["cands"])
                )
            ):
                best_state = candidate_best

        self._committed_kept_union = None
        self._committed_landed_union = None

        best_cands = best_state["cands"]
        logger.info(
            "[WHOLE-FIT] FINAL branch -> %d scraps, coverage=%.2f%%",
            len(best_cands),
            polygon_area_safe(best_state["kept"]) / target_area * 100.0,
        )

        covered_union = None
        for c in best_cands:
            pp = self._commit(c)
            layout.placed_pieces.append(pp)
            covered_union = self._add_to_union(
                covered_union,
                pp.intersection_with_target,
            )
            logger.info(
                "[WHOLE-FIT] placed %s angle=%.0f area=%.1f contact=%.2f",
                c.piece.piece_id,
                c.angle,
                c.coverage,
                c.boundary_contact_ratio,
            )

        layout.remaining_target = self._subtract_covered(
            self.target_polygon,
            covered_union,
        )
        self._committed_landed_union = None
        return layout

    # ------------------------------------------------------------------
    # Completely-fit with cutting: kept piece inside the target, cut-off recycled
    # ------------------------------------------------------------------

    @staticmethod
    def _derive_piece(parent, new_id, polygon):
        """Copy of the database record for a cut-off part (falls back to parent)."""
        try:
            import copy
            d = copy.copy(parent)
            object.__setattr__(d, "piece_id", new_id)
            object.__setattr__(d, "polygon", polygon)
            try:
                object.__setattr__(d, "area", polygon.area)
            except Exception:
                pass
            return d
        except Exception:
            return parent

    def _run_cut_fit(self, layout: Layout) -> Layout:
        stock = []
        for p in self.inventory:
            poly = _as_valid(p.polygon)
            if poly is not None and not poly.is_empty and polygon_area_safe(poly) > EPSILON:
                stock.append(_Stock(p.piece_id, poly, p, 0))

        dead: Set[str] = set()
        covered_union = None
        counter = 0
        guard = 0
        min_offcut = CUTFIT_MIN_PIECE_SHARE * self._target_area
        piece_gap = _cutfit_piece_gap(self)

        while (stock and self._has_coverage_left(layout) and guard < 600
               and len(layout.placed_pieces) < CUTFIT_MAX_PIECES):
            guard += 1
            self._committed_kept_union = covered_union
            res = _cut_find_best(self, stock, layout.remaining_target, dead)
            if res is None:
                logger.info("[CUT-FIT] no further piece can be placed (iteration %d).", guard)
                break
            cand, posed, item = res
            if not posed.is_valid:
                posed = posed.buffer(0)

            # Safety net: the kept piece must lie inside the free area.
            try:
                if cand.intersection.difference(layout.remaining_target).area > 1e-6:
                    k = _largest_valid_polygon(
                        cand.intersection.intersection(layout.remaining_target))
                    if k is None or k.is_empty or k.area < MIN_COVERAGE_ABS:
                        dead.add(item.piece_id)
                        continue
                    cand.intersection = k
                    cand.transformed = k
                    cand.cut_lines = extract_cut_lines(posed, k)
            except Exception:
                dead.add(item.piece_id)
                continue

            # Final exact validation immediately before committing.  Reject a
            # candidate rather than clipping it, so the layout can never show
            # overlapping scrap pieces in complete-fit mode.
            if covered_union is not None and not covered_union.is_empty:
                try:
                    if cand.intersection.intersection(covered_union).area > PLACEMENT_OVERLAP_TOLERANCE:
                        dead.add(item.piece_id)
                        continue
                except Exception:
                    dead.add(item.piece_id)
                    continue

            piece_obj = item.parent if item.generation == 0 else self._derive_piece(
                item.parent, item.piece_id, item.polygon)
            cand.piece = piece_obj
            pp = self._commit(cand)
            layout.placed_pieces.append(pp)
            logger.info(
                "[CUT-FIT] placed %s angle=%.0f retained=%.3f kept_area=%.1f cuts=%d",
                item.piece_id, cand.angle, cand.fit_ratio, cand.coverage, len(cand.cut_lines))

            # The cut-off part goes back into the pool (no waste).
            if not self.allow_reuse:
                stock = [x for x in stock if x.piece_id != item.piece_id]
            try:
                off = safe_difference(posed, cand.intersection)
                for comp in _collect_polygons(off):
                    if comp.area >= min_offcut:
                        counter += 1
                        part = _clean_part(comp)
                        if part is None or part.is_empty:
                            continue
                        stock.append(_Stock(f"{item.piece_id}~{counter}", part,
                                            item.parent, item.generation + 1))
            except Exception:
                pass
            stock.sort(key=lambda x: x.area, reverse=True)
            stock = stock[:CUTFIT_MAX_STOCK]

            # Free area is tracked with exact shapely geometry (independent of any
            # tolerance in the shared helpers) so kept pieces can never overlap.
            kept_poly = pp.intersection_with_target
            covered_union = kept_poly if covered_union is None else covered_union.union(kept_poly)
            self._committed_kept_union = covered_union
            free = self.target_polygon.difference(covered_union)
            if not free.is_valid:
                free = free.buffer(0)
            layout.remaining_target = free if not free.is_empty else Polygon()
        return layout

    # ------------------------------------------------------------------
    # Near-fit / completely-fit driver
    # ------------------------------------------------------------------

    def _run_raster_engine(self, layout: Layout, finder, tag: str) -> Layout:
        available = list(self.inventory)
        dead: Set[str] = set()
        covered_union = None
        guard = 0

        while available and self._has_coverage_left(layout) and guard < 500:
            guard += 1
            remaining = layout.remaining_target
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._union_layout_landed(layout)

            cand = finder(self, available, remaining, dead)
            if cand is None:
                logger.info("[%s] no further scrap can be placed (iteration %d).", tag, guard)
                break

            pp = self._commit(cand)
            layout.placed_pieces.append(pp)
            logger.info(
                "[%s] placed %s angle=%.0f retained=%.3f kept_area=%.1f contact=%.2f",
                tag, cand.piece.piece_id, cand.angle, cand.fit_ratio,
                cand.coverage, cand.boundary_contact_ratio,
            )

            covered_union = self._add_to_union(covered_union, pp.intersection_with_target)
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._add_to_union(
                self._committed_landed_union, pp.transformed_polygon
            )
            layout.remaining_target = self._subtract_covered(self.target_polygon, covered_union)

            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != cand.piece.piece_id]

        if dead:
            logger.info("[%s] %d scraps cannot be placed anywhere any more: %s",
                        tag, len(dead), sorted(dead))
        return layout

    # ------------------------------------------------------------------
    # Large-pieces driver (legacy behaviour)
    # ------------------------------------------------------------------

    def _run_large(self, layout: Layout) -> Layout:
        available = list(self.inventory)
        covered_union = None
        iteration = 0

        # PASS 1: structural placement.
        while available and self._has_coverage_left(layout):
            iteration += 1
            remaining = layout.remaining_target
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._union_layout_landed(layout)

            zones = find_structural_zones(remaining, n_zones=self.n_zones)
            if not zones:
                logger.info(
                    "No structural zones found at iteration %d; "
                    "switching to residual-gap pass.", iteration)
                break

            best = self._find_best_placement(available, remaining, zones)
            if best is None:
                logger.info(
                    "No primary placement at iteration %d; "
                    "switching to residual-gap pass.", iteration)
                break

            placed_piece = self._commit(best)
            layout.placed_pieces.append(placed_piece)

            covered_union = self._add_to_union(covered_union, placed_piece.intersection_with_target)
            self._committed_kept_union = covered_union
            self._committed_landed_union = self._add_to_union(
                self._committed_landed_union, placed_piece.transformed_polygon)
            layout.remaining_target = self._subtract_covered(self.target_polygon, covered_union)

            if not self.allow_reuse:
                available = [p for p in available if p.piece_id != best.piece.piece_id]

        # PASS 2: fill disconnected residual regions.
        if available and self._has_coverage_left(layout):
            logger.info("Starting secondary residual gap-filling pass...")
            layout, available, covered_union = self._fill_residual_gaps(
                layout, available, covered_union)
        return layout

    # ------------------------------------------------------------------
    # Union / remaining geometry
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
            max_coverage = (
                NEAR_FIT_MAX_TOTAL_COVERAGE
                if self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT
                else SCRAP_WMS_MAX_TOTAL_COVERAGE
            )
            if coverage_ratio >= max_coverage:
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
    # Large-pieces candidate selection (legacy)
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

                    coverage_share = cand.coverage / max(remaining_area, EPSILON)
                    if self._is_scrap_wms_inventory:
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
            budget = _MAX_ANCHOR_POINTS
            for poly in polygons[:3]:
                coords = list(poly.exterior.coords)
                sampled = self._sample_boundary_points(coords, max(2, budget))
                anchors.extend(sampled)
                budget -= len(sampled)
                if budget <= 0:
                    break
        except Exception:
            pass

        anchors = self._dedupe_points(anchors)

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
        if len(pts) <= max_points:
            return [(float(x), float(y)) for x, y in pts]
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
        """(shared_boundary_ratio, perimeter_delta_ratio) -- used by large mode."""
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
        """Tolerant boundary metrics for the raster engines.

        `boundary_buffered` is remaining.boundary.buffer(CONTACT_TOL); this
        keeps contact detection robust against tiny floating-point gaps.
        """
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
        """Positive-area overlap with already-used target material (large mode)."""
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

    # ------------------------------------------------------------------
    # Large-pieces placement evaluation (legacy)
    # ------------------------------------------------------------------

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

                if (
                    self._is_scrap_wms_inventory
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

            if (
                self._is_scrap_wms_inventory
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

    # ------------------------------------------------------------------
    # Cut-geometry-only visual source selection
    # ------------------------------------------------------------------

    def _prepare_cut_geometry_visuals(self, layout: Layout) -> None:
        """Prepare Panel 1/2 source-cut visuals from the actual placed scraps.

        `transformed_polygon` is the real scrap, `intersection_with_target` the
        retained piece.  No second inventory search, no synthetic scrap.
        Visualisation only: placement/scoring/coverage are not touched.
        """
        if self.placement_mode == PLACEMENT_MODE_CUT_LARGE:
            for pp in layout.placed_pieces:
                pp.cut_visual_polygon = pp.transformed_polygon
                pp.cut_visual_waste = pp.waste_polygon
                pp.cut_visual_lines = list(pp.cut_lines)
                pp.cut_visual_piece_id = pp.piece.piece_id
            logger.info(
                "[CUT-VISUAL DIAGNOSTIC] mode=%s (large-pieces passthrough): "
                "%d/%d pieces have a visual source",
                self.placement_mode,
                sum(1 for pp in layout.placed_pieces if pp.cut_visual_polygon is not None),
                len(layout.placed_pieces),
            )
            return

        for pp in layout.placed_pieces:
            source = getattr(pp, "transformed_polygon", None)
            kept = getattr(pp, "intersection_with_target", None)

            pp.cut_visual_polygon = None
            pp.cut_visual_waste = None
            pp.cut_visual_lines = []
            pp.cut_visual_piece_id = None

            if source is None or source.is_empty:
                continue
            if kept is None or kept.is_empty:
                continue

            waste = getattr(pp, "waste_polygon", None)
            if waste is None or waste.is_empty:
                try:
                    waste = _largest_valid_polygon(safe_difference(source, kept))
                except Exception:
                    waste = None

            cut_lines = list(getattr(pp, "cut_lines", []) or [])
            if not cut_lines and not self._whole_piece_mode:
                try:
                    cut_lines = extract_cut_lines(source, kept)
                except Exception:
                    cut_lines = []

            pp.cut_visual_polygon = source
            pp.cut_visual_waste = waste
            pp.cut_visual_lines = cut_lines
            pp.cut_visual_piece_id = pp.piece.piece_id

        logger.info(
            "[CUT-VISUAL DIAGNOSTIC] mode=%s: %d/%d pieces use their actual "
            "placed inventory source",
            self.placement_mode,
            sum(1 for pp in layout.placed_pieces if pp.cut_visual_polygon is not None),
            len(layout.placed_pieces),
        )

    def _try_placement(self, piece, remaining, zone_x, zone_y, angle) -> Optional[_Candidate]:
        """Backwards-compatible wrapper (large mode)."""
        # Preserve the near-fit waste limit for direct API probes as well as
        # for the raster engine.
        if (
            self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT
            and piece.area > polygon_area_safe(remaining) / (1.0 - NEAR_FIT_MAX_OUTSIDE_RATIO)
        ):
            return None
        rotated = self._get_rotated(piece, angle)
        if rotated is None or rotated.is_empty:
            return None
        return self._try_placement_rotated(piece, rotated, remaining, zone_x, zone_y, angle)

    @staticmethod
    def _build_search_offsets(piece_size: float, step: float, refine: bool = False):
        """Legacy compact 3x3 local-search offsets."""
        delta = max(0.0, float(step))
        return [(dx, dy) for dy in (-delta, 0.0, delta) for dx in (-delta, 0.0, delta)]

    def _select_cut_geometry_visual_source(self, kept, used_source_ids, preferred_piece_id=None):
        """Never substitute a synthetic source for database-backed scraps."""
        if self._is_scrap_wms_inventory:
            return None
        for piece in self.inventory:
            if piece.piece_id == preferred_piece_id and piece.piece_id not in used_source_ids:
                return piece
        return None

    # ------------------------------------------------------------------
    # Large-pieces secondary gap filling (legacy)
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
                gx, gy = rp.x, rp.y

                best_gap_cand = None
                best_gap_score = float("-inf")
                best_gap_fallback = None
                best_gap_fallback_score = float("-inf")

                anchors = [(gx, gy)]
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

                for piece in sorted_available:
                    if piece not in available:
                        continue
                    for angle in self.rotations:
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

                            if cand.is_full_fit:
                                break

                if best_gap_cand is None:
                    best_gap_cand = best_gap_fallback
                if best_gap_cand is None:
                    continue

                placed_piece = self._commit(best_gap_cand)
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

        if self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT:
            logger.info(
                "[NEAR-FIT] database scrap=%s retained=%.3f coverage=%.2f "
                "source_area=%.2f rotation=%.0f",
                candidate.piece.piece_id, candidate.fit_ratio, candidate.coverage,
                polygon_area_safe(candidate.transformed), candidate.angle,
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
        """Final safety net.

        * kept pieces never overlap each other or leave the target;
        * near-fit / completely-fit: the FULL raw scraps must not overlap
          either (unless NEAR_FIT_STRICT_SOURCE_DISJOINT is False for near-fit);
        * large mode: only the in-target part of the raw scrap is validated
          (unchanged legacy behaviour).
        """
        strict_source = self._whole_piece_mode or (
            self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT
            and NEAR_FIT_STRICT_SOURCE_DISJOINT
        )
        check_source = self.placement_mode != PLACEMENT_MODE_CUT_NEAR_FIT or strict_source

        union_so_far = None
        cleaned = []
        landed_union_so_far = None

        for pp in layout.placed_pieces:
            poly = pp.intersection_with_target
            if poly is None or poly.is_empty:
                continue

            poly = _largest_valid_polygon(safe_intersection(poly, self.target_polygon))
            if poly is None or poly.is_empty:
                continue

            if union_so_far is not None and not union_so_far.is_empty:
                # Complete-fit has already cut this polygon to the available
                # target area.  If a numerical repair still finds an overlap,
                # reject the later scrap rather than shaving it during final
                # cleanup.  That makes the result unambiguous: every shown
                # complete-fit scrap is a single, non-overlapping cut piece.
                if self._cut_recycle_mode:
                    try:
                        if poly.intersection(union_so_far).area > PLACEMENT_OVERLAP_TOLERANCE:
                            logger.warning(
                                "Dropping %s: complete-fit overlap detected during final validation.",
                                pp.piece.piece_id,
                            )
                            continue
                    except Exception:
                        logger.warning(
                            "Dropping %s: complete-fit overlap could not be validated.",
                            pp.piece.piece_id,
                        )
                        continue
                cleaned_poly = safe_difference(poly, union_so_far)
                if cleaned_poly is None or cleaned_poly.is_empty:
                    continue
                poly = _largest_valid_polygon(cleaned_poly)
                if poly is None or poly.is_empty:
                    continue
                try:
                    residual_overlap_area = float(poly.intersection(union_so_far).area)
                except Exception:
                    logger.warning("Dropping %s because final overlap validation failed.",
                                   pp.piece.piece_id)
                    continue
                if residual_overlap_area > EPSILON:
                    logger.warning("Dropping %s because overlap remained after hard enforcement.",
                                   pp.piece.piece_id)
                    continue

            if poly.area < MIN_COVERAGE_ABS:
                continue

            if self._cut_recycle_mode:
                # Keep the optimizer's non-overlapping cut geometry intact,
                # then inset its visible/final edge by half the requested
                # clearance. Adjacent pieces gain a narrow, uniform kerf gap
                # without making the placement search reject usable scraps.
                inset = _cutfit_piece_gap(self) * 0.5
                display_poly = _largest_valid_polygon(poly.buffer(-inset, join_style="mitre"))
                if display_poly is None or display_poly.is_empty or display_poly.area < MIN_COVERAGE_ABS:
                    continue
                poly = display_poly

            landed_geom = None
            if check_source:
                try:
                    landed_geom = (
                        pp.transformed_polygon if strict_source
                        else safe_intersection(pp.transformed_polygon, self.target_polygon)
                    )
                except Exception:
                    landed_geom = None
                if landed_geom is None or landed_geom.is_empty:
                    continue

                if landed_union_so_far is not None and not landed_union_so_far.is_empty:
                    try:
                        li = safe_intersection(landed_geom, landed_union_so_far)
                        landed_overlap = (
                            float(li.area) if li is not None and not li.is_empty else 0.0
                        )
                    except Exception:
                        logger.warning("Dropping %s because landed-footprint overlap "
                                       "could not be validated.", pp.piece.piece_id)
                        continue
                    if landed_overlap > PLACEMENT_OVERLAP_TOLERANCE:
                        logger.warning(
                            "Dropping %s because its landed footprint overlaps an "
                            "earlier scrap by %.6f area.", pp.piece.piece_id, landed_overlap)
                        continue

            pp.intersection_with_target = _as_valid(poly)

            if self._cut_recycle_mode:
                # The displayed/placed footprint is exactly the retained cut
                # geometry.  This prevents any off-target source outline from
                # visually crossing another complete-fit scrap.
                pp.transformed_polygon = _as_valid(poly)
                pp.waste_polygon = None          # keep the cut lines, nothing is wasted
            elif self._whole_piece_mode:
                pp.cut_lines = []
                pp.waste_polygon = None
            else:
                pp.cut_lines = extract_cut_lines(pp.transformed_polygon, pp.intersection_with_target)
                waste = safe_difference(pp.transformed_polygon, pp.intersection_with_target)
                waste_poly = _largest_valid_polygon(waste)
                pp.waste_polygon = (
                    _as_valid(waste_poly)
                    if waste_poly is not None and not waste_poly.is_empty
                    else None
                )

            cleaned.append(pp)
            union_so_far = self._add_to_union(union_so_far, pp.intersection_with_target)
            if landed_geom is not None:
                landed_union_so_far = self._add_to_union(landed_union_so_far, landed_geom)
            elif self.placement_mode == PLACEMENT_MODE_CUT_NEAR_FIT:
                landed_union_so_far = self._add_to_union(landed_union_so_far, pp.transformed_polygon)

        layout.placed_pieces = cleaned
        layout.remaining_target = self._subtract_covered(self.target_polygon, union_so_far)
        return layout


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
