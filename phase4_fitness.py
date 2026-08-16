"""
phase4_fitness.py — Phase 4: Fitness Scoring & Best Layout Selection

Purpose
-------
Phase 4 evaluates a completed Phase-3 layout using:

    1. hard inter-piece overlap validation
    2. cut quality / cut complexity
    3. uncovered-area fragmentation
    4. target coverage
    5. material waste
    6. perimeter/interface quality

The public API remains compatible with the existing pipeline:
    FitnessEvaluator(weights=(w1, w2, w3, w4))
    FitnessEvaluator.score(layout)
    FitnessEvaluator.breakdown(layout, scale_factor)
    BestLayoutSelector

Perimeter / interface quality
-----------------------------
For a puzzle-like arrangement, coverage alone is not enough. A layout can cover
100% of the target while being highly fragmented into awkward pieces.

For a valid non-overlapping tiling:

    sum(piece perimeters)
        = target perimeter + 2 * internal interface length

Therefore the excess perimeter

    excess = max(0, sum(piece perimeters) - target perimeter)

is a useful measure of internal interfaces / fragmentation.

Lower excess perimeter is better.

The score also checks the mismatch between the union boundary and the target
boundary. This remains small when the kept geometry follows the target contour.

Compatibility
-------------
The existing four fitness weights are preserved:

    (w1, w2, w3, w4)
        w1 -> cut quality
        w2 -> fragmentation / perimeter quality
        w3 -> coverage
        w4 -> material waste

Perimeter is intentionally folded into the existing w2 term so no caller has
to change from a 4-tuple to a 5-tuple.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from geometry_utils import _collect_polygons, safe_intersection, safe_union
from models import FitnessResult, Layout

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Normalisation constants
# ---------------------------------------------------------------------------

_MAX_CUTS = 30
_COMPLEXITY_PERIM_RATIO = 3.0
_MAX_HOLE_COMPONENTS = 8

# Inter-piece overlap tolerance. Any meaningful positive-area overlap
# invalidates the layout.
OVERLAP_TOLERANCE = 1.0e-6
OUTSIDE_TOLERANCE = 1.0e-6

# Perimeter limits. These are deliberately generous because arbitrary
# inventory polygons can have many vertices.
_MAX_EXCESS_PERIM_RATIO = 4.0
_MAX_BOUNDARY_MISMATCH_RATIO = 1.0

# Internal split of the existing fragmentation weight (w2).
# This preserves the four-weight API while making perimeter a real objective.
FRAGMENTATION_SHARE = 0.45
PERIMETER_SHARE = 0.55


class FitnessEvaluator:
    """
    Compute a scalar fitness score for a Layout.

    Higher is better.

    Existing four weights remain supported:
        (w1, w2, w3, w4)

    w1 = cut quality
    w2 = combined fragmentation + perimeter quality
    w3 = coverage
    w4 = material waste

    The combined w2 term is intentionally used instead of introducing a fifth
    constructor parameter, so Phase 2 and the current application remain
    compatible.
    """

    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (0.10, 0.20, 0.60, 0.10),
    ):
        if len(weights) != 4:
            raise ValueError(
                "FitnessEvaluator expects exactly four weights "
                "(cut_quality, fragmentation_perimeter, coverage, waste)."
            )

        self.w1, self.w2, self.w3, self.w4 = weights

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _overlap_area(layout: Layout) -> float:
        """
        Compute actual overlap between FINAL KEPT polygons.

        Never use transformed_polygon here because that field intentionally
        contains the full landed scrap footprint for cut accounting.
        """
        total = 0.0
        placed = layout.placed_pieces

        for i in range(len(placed)):
            a = placed[i].intersection_with_target
            if a is None or a.is_empty:
                continue

            ab = a.bounds

            for j in range(i + 1, len(placed)):
                b = placed[j].intersection_with_target
                if b is None or b.is_empty:
                    continue

                bb = b.bounds

                if (
                    ab[2] < bb[0]
                    or ab[0] > bb[2]
                    or ab[3] < bb[1]
                    or ab[1] > bb[3]
                ):
                    continue

                inter = safe_intersection(a, b)
                if inter is not None and not inter.is_empty:
                    total += inter.area

        return total

    @staticmethod
    def _kept_union(layout: Layout):
        """Return the union of all final kept piece geometries."""
        polys = [
            pp.intersection_with_target
            for pp in layout.placed_pieces
            if pp.intersection_with_target is not None
            and not pp.intersection_with_target.is_empty
        ]

        if not polys:
            return None

        return safe_union(polys)

    @staticmethod
    def _outside_area(layout: Layout) -> float:
        """Return kept geometry that lies outside the target silhouette."""
        target = layout.target_polygon
        if target is None or target.is_empty:
            return 0.0

        kept = FitnessEvaluator._kept_union(layout)
        if kept is None or kept.is_empty:
            return 0.0

        try:
            outside = kept.difference(target)
            return float(outside.area) if outside is not None and not outside.is_empty else 0.0
        except Exception:
            # A geometry failure is treated conservatively as an invalid layout
            # rather than silently accepting outside material.
            return float(target.area)

    @staticmethod
    def _perimeter_metrics(layout: Layout):
        """
        Measure how cleanly the kept pieces describe the target perimeter.

        The metric has three parts:
          * excess piece perimeter: internal interfaces/fragmentation;
          * outer-boundary mismatch: deviation from the target silhouette;
          * interface consistency: whether the piece union remains a single
            coherent boundary instead of many disconnected fragments.

        Lower excess/mismatch and a coherent union are better.
        """
        target = layout.target_polygon
        if target is None or target.is_empty:
            return {
                "total_piece_perimeter": 0.0,
                "target_perimeter": 0.0,
                "excess_perimeter": 0.0,
                "excess_perimeter_norm": 0.0,
                "internal_interface_length": 0.0,
                "internal_interface_norm": 0.0,
                "boundary_mismatch": 0.0,
                "boundary_mismatch_norm": 0.0,
                "coherence_penalty": 0.0,
                "perimeter_quality": 1.0,
            }

        target_perim = float(target.exterior.length)
        kept_union = FitnessEvaluator._kept_union(layout)

        total_piece_perim = 0.0
        for pp in layout.placed_pieces:
            poly = pp.intersection_with_target
            if poly is not None and not poly.is_empty:
                total_piece_perim += float(poly.boundary.length)

        excess = max(0.0, total_piece_perim - target_perim)
        # For a valid non-overlapping tiling, excess/2 approximates the total
        # shared interface length between pieces.
        internal_interface = 0.5 * excess

        excess_norm = (
            excess / (excess + max(target_perim * _MAX_EXCESS_PERIM_RATIO, 1e-12))
            if target_perim > 0
            else 0.0
        )

        boundary_mismatch = 0.0
        component_count = 0
        if kept_union is not None and not kept_union.is_empty:
            try:
                boundary_sym = kept_union.boundary.symmetric_difference(target.boundary)
                boundary_mismatch = float(boundary_sym.length)
            except Exception:
                boundary_mismatch = float(target_perim)

            try:
                component_count = len(_collect_polygons(kept_union))
            except Exception:
                component_count = 1

        boundary_mismatch_norm = (
            boundary_mismatch /
            (boundary_mismatch + max(target_perim * _MAX_BOUNDARY_MISMATCH_RATIO, 1e-12))
            if target_perim > 0
            else 0.0
        )

        # Multiple disconnected kept components are undesirable for a puzzle
        # assembly. Keep this penalty small because coverage and perimeter are
        # already measuring most of the effect.
        coherence_penalty = min(max(component_count - 1, 0) / _MAX_HOLE_COMPONENTS, 1.0)

        perimeter_quality = 1.0 - (
            0.50 * excess_norm
            + 0.35 * boundary_mismatch_norm
            + 0.15 * coherence_penalty
        )

        return {
            "total_piece_perimeter": total_piece_perim,
            "target_perimeter": target_perim,
            "excess_perimeter": excess,
            "excess_perimeter_norm": excess_norm,
            "internal_interface_length": internal_interface,
            "internal_interface_norm": excess_norm,
            "boundary_mismatch": boundary_mismatch,
            "boundary_mismatch_norm": boundary_mismatch_norm,
            "coherence_penalty": coherence_penalty,
            "perimeter_quality": max(0.0, min(1.0, perimeter_quality)),
        }

    # ------------------------------------------------------------------
    # Main score
    # ------------------------------------------------------------------

    def score(self, layout: Layout) -> float:
        """Compute and return the scalar fitness score."""
        if layout.target_polygon is None or layout.target_polygon.is_empty:
            return 0.0

        target_area = float(layout.target_polygon.area)
        if target_area <= 0.0:
            return 0.0

        # --------------------------------------------------------------
        # Hard constraint: overlap
        # --------------------------------------------------------------
        overlap_area_total = self._overlap_area(layout)

        if overlap_area_total > OVERLAP_TOLERANCE:
            # A layout with real inter-piece overlap is invalid and must never
            # win merely because of high coverage.
            return -1000.0 - (overlap_area_total / target_area) * 500.0

        outside_area = self._outside_area(layout)
        if outside_area > OUTSIDE_TOLERANCE:
            # C1 hard constraint: kept pieces must remain inside the target
            # silhouette. Never trade outside material for a higher score.
            return -900.0 - (outside_area / target_area) * 500.0

        # --------------------------------------------------------------
        # Penalty 1: cut quality
        # --------------------------------------------------------------
        target_perim = float(layout.target_polygon.exterior.length)

        cuts_norm = layout.total_cuts / (layout.total_cuts + _MAX_CUTS) if layout.total_cuts > 0 else 0.0

        total_complexity = sum(
            cl.complexity
            for pp in layout.placed_pieces
            for cl in pp.cut_lines
        )

        max_complexity = target_perim * _COMPLEXITY_PERIM_RATIO

        complexity_norm = (
            min(total_complexity / max_complexity, 1.0)
            if max_complexity > 0.0
            else 0.0
        )

        cut_quality_norm = 0.5 * cuts_norm + 0.5 * complexity_norm

        # --------------------------------------------------------------
        # Penalty 2: uncovered fragmentation
        # --------------------------------------------------------------
        uncov_norm = min(layout.uncovered_area / target_area, 1.0)

        if (
            layout.remaining_target is not None
            and not layout.remaining_target.is_empty
        ):
            n_holes = len(_collect_polygons(layout.remaining_target))
            hole_norm = min(n_holes / _MAX_HOLE_COMPONENTS, 1.0)
        else:
            n_holes = 0
            hole_norm = 0.0

        fragmentation_norm = uncov_norm * (0.4 + 0.6 * hole_norm)

        # --------------------------------------------------------------
        # Penalty 3: coverage
        # --------------------------------------------------------------
        coverage_penalty = uncov_norm ** 1.2

        # --------------------------------------------------------------
        # Penalty 4: material waste
        # --------------------------------------------------------------
        total_piece_area = sum(
            pp.piece.area for pp in layout.placed_pieces
        )

        if total_piece_area > 0.0:
            # Keep information even when waste exceeds 100% of placed material.
            # Saturating at 1.0 made 77% and 170% waste indistinguishable.
            waste_ratio = max(0.0, layout.total_waste_area / total_piece_area)
            material_waste_norm = waste_ratio / (1.0 + waste_ratio)
        else:
            material_waste_norm = 0.0

        # --------------------------------------------------------------
        # Perimeter / interface quality
        # --------------------------------------------------------------
        perimeter = self._perimeter_metrics(layout)
        perimeter_penalty = 1.0 - perimeter["perimeter_quality"]

        # Combine old fragmentation objective with the new perimeter objective.
        # Existing w2 is retained; no fifth weight is required.
        combined_fragmentation_perimeter = (
            FRAGMENTATION_SHARE * fragmentation_norm
            + PERIMETER_SHARE * perimeter_penalty
        )

        fitness = (
            -self.w1 * cut_quality_norm
            -self.w2 * combined_fragmentation_perimeter
            -self.w3 * coverage_penalty
            -self.w4 * material_waste_norm
        )

        logger.debug(
            "score | cut=%.3f | frag=%.3f | perimeter=%.3f | "
            "coverage=%.3f | waste=%.3f | outside=%.6f -> %.5f",
            cut_quality_norm,
            fragmentation_norm,
            perimeter_penalty,
            coverage_penalty,
            material_waste_norm,
            outside_area,
            fitness,
        )

        return fitness

    # ------------------------------------------------------------------
    # Detailed breakdown
    # ------------------------------------------------------------------

    def breakdown(
        self,
        layout: Layout,
        scale_factor: float,
    ) -> Dict:
        """Return detailed score components for reporting."""
        if layout.target_polygon is None or layout.target_polygon.is_empty:
            return {}

        target_area = layout.target_polygon.area
        target_perim = layout.target_polygon.exterior.length

        uncov_norm = (
            min(layout.uncovered_area / target_area, 1.0)
            if target_area
            else 0.0
        )

        total_complexity = sum(
            cl.complexity
            for pp in layout.placed_pieces
            for cl in pp.cut_lines
        )

        max_complexity = target_perim * _COMPLEXITY_PERIM_RATIO

        complexity_norm = (
            min(total_complexity / max_complexity, 1.0)
            if max_complexity
            else 0.0
        )

        cuts_norm = layout.total_cuts / (layout.total_cuts + _MAX_CUTS) if layout.total_cuts > 0 else 0.0

        cut_quality_norm = (
            0.5 * cuts_norm
            + 0.5 * complexity_norm
        )

        if layout.remaining_target and not layout.remaining_target.is_empty:
            n_holes = len(_collect_polygons(layout.remaining_target))
            hole_norm = min(n_holes / _MAX_HOLE_COMPONENTS, 1.0)
        else:
            n_holes = 0
            hole_norm = 0.0

        fragmentation_norm = (
            uncov_norm * (0.4 + 0.6 * hole_norm)
        )

        total_piece_area = sum(
            pp.piece.area
            for pp in layout.placed_pieces
        )

        if total_piece_area > 0:
            waste_ratio = max(0.0, layout.total_waste_area / total_piece_area)
            material_waste_norm = waste_ratio / (1.0 + waste_ratio)
        else:
            material_waste_norm = 0.0

        coverage_penalty = uncov_norm ** 1.2

        perimeter = self._perimeter_metrics(layout)
        perimeter_penalty = 1.0 - perimeter["perimeter_quality"]

        combined_fragmentation_perimeter = (
            FRAGMENTATION_SHARE * fragmentation_norm
            + PERIMETER_SHARE * perimeter_penalty
        )

        overlap_area = self._overlap_area(layout)
        outside_area = self._outside_area(layout)

        return {
            "scale_factor": scale_factor,

            # Raw geometry / quality
            "overlap_area": overlap_area,
            "outside_area": outside_area,
            "num_cuts": layout.total_cuts,
            "total_cut_length": layout.total_cut_length,
            "total_cut_complexity": total_complexity,
            "uncovered_area": layout.uncovered_area,
            "uncovered_holes": n_holes,
            "waste_area": layout.total_waste_area,
            "total_piece_area": total_piece_area,
            "pieces_used": layout.num_pieces_used,

            # Perimeter / interface
            "target_perimeter": perimeter["target_perimeter"],
            "total_piece_perimeter": perimeter["total_piece_perimeter"],
            "excess_perimeter": perimeter["excess_perimeter"],
            "excess_perimeter_norm": perimeter["excess_perimeter_norm"],
            "internal_interface_length": perimeter["internal_interface_length"],
            "internal_interface_norm": perimeter["internal_interface_norm"],
            "coherence_penalty": perimeter["coherence_penalty"],
            "boundary_mismatch": perimeter["boundary_mismatch"],
            "boundary_mismatch_norm": perimeter["boundary_mismatch_norm"],
            "perimeter_quality": perimeter["perimeter_quality"],
            "perimeter_penalty": perimeter_penalty,

            # Percentages
            "coverage_pct": (
                100.0 * layout.coverage_ratio
            ),
            "uncovered_pct": (
                100.0 * layout.uncovered_area / target_area
                if target_area
                else 0.0
            ),
            "material_waste_pct": (
                100.0 * layout.total_waste_area / total_piece_area
                if total_piece_area
                else 0.0
            ),

            # Normalised penalties
            "cuts_norm": cuts_norm,
            "complexity_norm": complexity_norm,
            "cut_quality_norm": cut_quality_norm,
            "hole_count": n_holes,
            "fragmentation_norm": fragmentation_norm,
            "coverage_penalty": coverage_penalty,
            "material_waste_norm": material_waste_norm,
            "combined_fragmentation_perimeter": (
                combined_fragmentation_perimeter
            ),

            # Final
            "score": self.score(layout),

            "weights": {
                "w1_cut_quality": self.w1,
                "w2_fragmentation_perimeter": self.w2,
                "w3_coverage": self.w3,
                "w4_material_waste": self.w4,
            },
        }


# ---------------------------------------------------------------------------
# Selector
# ---------------------------------------------------------------------------

class BestLayoutSelector:
    """
    Accumulate FitnessResult objects from all scale iterations and expose
    the winning configuration plus a detailed report.
    """

    def __init__(self):
        self.results: List[FitnessResult] = []

    def add(self, result: FitnessResult) -> None:
        self.results.append(result)

    def add_all(self, results: List[FitnessResult]) -> None:
        self.results.extend(results)

    def best(self) -> Optional[FitnessResult]:
        return (
            max(self.results, key=lambda r: r.score)
            if self.results
            else None
        )

    def top_k(self, k: int = 3) -> List[FitnessResult]:
        return sorted(
            self.results,
            key=lambda r: r.score,
            reverse=True,
        )[:k]

    def score_curve(self) -> List[Tuple[float, float]]:
        return sorted(
            (r.scale_factor, r.score)
            for r in self.results
        )

    def report(
        self,
        evaluator: Optional[FitnessEvaluator] = None,
    ) -> str:
        evaluator = evaluator or FitnessEvaluator()

        lines = [
            "=" * 92,
            "   MULTI-SCALE OPTIMISATION REPORT",
            "=" * 92,
            f"   {'Scale':>6} {'Score':>9} {'Cuts':>5} "
            f"{'Coverage':>9} {'Holes':>5} {'WastePc':>8} "
            f"{'PerimQ':>8} {'Pieces':>6}",
            "   " + "-" * 84,
        ]

        for result in sorted(
            self.results,
            key=lambda x: x.scale_factor,
        ):
            ly = result.layout

            total_piece_area = sum(
                pp.piece.area
                for pp in ly.placed_pieces
            )

            cov_pct = 100.0 * ly.coverage_ratio

            waste_pct = (
                100.0 * ly.total_waste_area / total_piece_area
                if total_piece_area
                else 0.0
            )

            remaining = ly.remaining_target

            n_holes = (
                len(_collect_polygons(remaining))
                if remaining is not None
                and not remaining.is_empty
                else 0
            )

            perimeter = evaluator._perimeter_metrics(ly)

            lines.append(
                f"   {result.scale_factor:>5.0%} "
                f"{result.score:>9.4f} "
                f"{ly.total_cuts:>5d} "
                f"{cov_pct:>8.1f}% "
                f"{n_holes:>5d} "
                f"{waste_pct:>7.1f}% "
                f"{perimeter['perimeter_quality']:>8.3f} "
                f"{ly.num_pieces_used:>6d}"
            )

        best = self.best()

        if best:
            ly = best.layout
            total_piece_area = sum(
                pp.piece.area
                for pp in ly.placed_pieces
            )

            target_area = (
                ly.target_polygon.area
                if ly.target_polygon
                else 1.0
            )

            remaining = ly.remaining_target

            n_holes = (
                len(_collect_polygons(remaining))
                if remaining is not None
                and not remaining.is_empty
                else 0
            )

            perimeter = evaluator._perimeter_metrics(ly)

            lines += [
                "=" * 92,
                (
                    f"   WINNER -> scale={best.scale_factor:.0%} "
                    f"score={best.score:.5f}"
                ),
                f"   Pieces used          : {ly.num_pieces_used}",
                f"   Total cuts           : {ly.total_cuts}",
                f"   Cut length           : {ly.total_cut_length:.2f}",
                (
                    f"   Coverage             : "
                    f"{100.0 * ly.coverage_ratio:.3f}%"
                ),
                (
                    f"   Uncovered            : "
                    f"{ly.uncovered_area:.2f} "
                    f"({100.0 * ly.uncovered_area / target_area:.3f}%)"
                ),
                f"   Uncovered holes      : {n_holes}",
                (
                    f"   Waste (piece %)      : "
                    f"{100.0 * ly.total_waste_area / total_piece_area:.2f}%"
                    if total_piece_area
                    else "   Waste (piece %)      : n/a"
                ),
                f"   Waste area           : {ly.total_waste_area:.2f}",
                (
                    f"   Target perimeter     : "
                    f"{perimeter['target_perimeter']:.2f}"
                ),
                (
                    f"   Piece perimeter      : "
                    f"{perimeter['total_piece_perimeter']:.2f}"
                ),
                (
                    f"   Excess/interface     : "
                    f"{perimeter['excess_perimeter']:.2f}"
                ),
                (
                    f"   Internal interface   : "
                    f"{perimeter['internal_interface_length']:.2f}"
                ),
                (
                    f"   Outside area         : "
                    f"{self._outside_area(ly):.6f}"
                ),
                (
                    f"   Boundary mismatch    : "
                    f"{perimeter['boundary_mismatch']:.2f}"
                ),
                (
                    f"   Perimeter quality    : "
                    f"{100.0 * perimeter['perimeter_quality']:.2f}%"
                ),
                "",
                "   Piece placements:",
            ]

            for i, pp in enumerate(
                ly.placed_pieces,
                1,
            ):
                piece_waste_pct = (
                    100.0 * pp.waste_area / pp.piece.area
                    if pp.piece.area
                    else 0.0
                )

                lines.append(
                    f"    [{i:2d}] "
                    f"{pp.piece.piece_id:<22} "
                    f"rot={pp.rotation_degrees:>4.0f}° "
                    f"pos=({pp.position[0]:>7.1f},"
                    f"{pp.position[1]:>7.1f}) "
                    f"covered={pp.covered_area:>8.1f} "
                    f"waste={pp.waste_area:>8.1f} "
                    f"({piece_waste_pct:>5.1f}%) "
                    f"cuts={pp.num_cuts}"
                )

        lines.append("=" * 92)
        return "\n".join(lines)
