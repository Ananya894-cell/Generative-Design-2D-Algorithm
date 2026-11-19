"""
phase2_multiscale.py — Phase 2: Multi-Scale Optimisation Loop

Rationale for sweeping scale:
  At 100% scale the target may be larger than any individual piece, forcing
  many cuts on every piece.  At 60% scale a single large rectangle might cover
  the torso completely (zero cuts).  The sweet spot — where piece geometry
  aligns with target zones — is different for every inventory and every prompt.
  Sweeping from scale_min to scale_max in small increments and scoring each
  layout with the Phase-4 fitness function finds that global optimum cheaply,
  since each layout evaluation is O(pieces x zones x rotations).

WINNER SELECTION:
  The best scale is selected primarily by COVERAGE.

  Selection priority:
    1. Valid geometry
    2. Highest coverage_ratio
    3. Fitness score only when coverage is equal
    4. Waste only as a final tie-breaker

  Cuts are NOT used to choose a layout when another valid layout has
  higher coverage.

  Example:
      40% -> 84.9% coverage
      50% -> 73.7% coverage
      60% -> 83.0% coverage

  The 40% layout must be selected because 84.9% is the highest coverage.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from geometry_utils import _as_valid
from models import EnvironmentBounds, FitnessResult, InventoryPiece
from phase3_layout import GreedyPlacementEngine
from phase4_fitness import (
    FitnessEvaluator,
    OUTSIDE_TOLERANCE,
    OVERLAP_TOLERANCE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optimized default placement search parameters
#
# These are kept exactly as before so that the existing execution speed,
# number of zones, and rotation search are not changed.
# ---------------------------------------------------------------------------

FAST_DEFAULT_ZONES = 6

FAST_DEFAULT_ROTATIONS = [
    0,
    45,
    90,
    135,
    180,
    225,
    270,
    315,
]


class MultiScaleOptimizer:
    """
    Sweeps the layout engine across a range of scale factors and collects
    a FitnessResult for each step.

    The base polygon passed to `run()` is assumed to already fill the
    environment bounds at scale=1.0. The optimizer rescales it at each step
    and re-centres it inside the bounds.

    Winner selection is based primarily on the highest valid coverage.
    """

    def __init__(
        self,
        inventory: List[InventoryPiece],
        bounds: EnvironmentBounds,
        scale_min: float = 0.50,
        scale_max: float = 1.00,
        scale_step: float = 0.05,
        fitness_weights: Tuple[float, float, float, float] = (
            0.25,
            0.15,
            0.40,
            0.20,
        ),
        layout_kwargs: dict | None = None,
    ):
        """
        Parameters
        ----------
        inventory
            Full piece inventory passed to GreedyPlacementEngine.

        bounds
            Environment bounding box.

        scale_min / scale_max
            Inclusive scale range.

        scale_step
            Increment between tested scales.

        fitness_weights
            (w1, w2, w3, w4) forwarded to FitnessEvaluator.

        layout_kwargs
            Extra keyword arguments for GreedyPlacementEngine.
        """

        self.inventory = inventory
        self.bounds = bounds
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.scale_step = scale_step

        self.evaluator = FitnessEvaluator(
            weights=fitness_weights
        )

        self.fitness_weights = fitness_weights

        # ------------------------------------------------------------------
        # Keep the existing fast defaults unchanged.
        # ------------------------------------------------------------------

        default_layout_params = {
            "n_structural_zones": FAST_DEFAULT_ZONES,
            "rotation_candidates": FAST_DEFAULT_ROTATIONS,
        }

        if layout_kwargs:
            default_layout_params.update(layout_kwargs)

        self.layout_kwargs = default_layout_params

        self.all_results: List[FitnessResult] = []

    # ----------------------------------------------------------------------
    def run(self, base_polygon: Polygon) -> FitnessResult:
        """
        Run the full multi-scale optimisation and return the best result.

        The winner is selected using:

            1. Valid geometry
            2. Highest coverage
            3. Fitness score as a tie-breaker
            4. Waste as a final tie-breaker

        Cuts are NOT used to prefer a lower-coverage layout.
        """

        # ------------------------------------------------------------------
        # Build the scale grid.
        #
        # This is unchanged so the same scales are evaluated and execution
        # speed remains unchanged.
        # ------------------------------------------------------------------

        scales = np.arange(
            self.scale_min,
            self.scale_max + self.scale_step * 0.5,
            self.scale_step,
        )

        scales = np.clip(
            scales,
            self.scale_min,
            self.scale_max,
        )

        logger.info(
            "Multi-scale optimisation: %d steps [%.0f%% -> %.0f%%]",
            len(scales),
            self.scale_min * 100,
            self.scale_max * 100,
        )

        self.all_results = []

        # ------------------------------------------------------------------
        # Evaluate independent scales concurrently. Each task creates its own
        # Phase-3 engine and all results are collected in the original scale
        # order, so the scoring and tie-breaking order remain unchanged.
        # A conservative worker cap avoids launching every heavy raster search
        # at once, especially on CPU-only machines.
        # ------------------------------------------------------------------

        max_workers = min(4, len(scales))
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="gd-scale",
        ) as executor:
            evaluated_results = list(
                executor.map(
                    self._evaluate_scale,
                    [base_polygon] * len(scales),
                    [float(scale) for scale in scales],
                )
            )

        for scale, result in zip(scales, evaluated_results):
            self.all_results.append(result)

            # --------------------------------------------------------------
            # Compute actual cut count and true waste percentage.
            # These values are informational and do not affect winner choice.
            # --------------------------------------------------------------

            total_cuts = sum(
                len(p.cut_lines)
                for p in result.layout.placed_pieces
            )

            total_scrap_used = sum(
                p.piece.area
                for p in result.layout.placed_pieces
            )

            total_waste_area = result.layout.total_waste_area

            waste_pct = (
                100.0 * total_waste_area / total_scrap_used
                if total_scrap_used > 0
                else 0.0
            )

            logger.info(
                "  scale=%4.0f%%  score=%7.4f  cuts=%2d  "
                "coverage=%5.1f%%  waste=%5.1f%%",
                scale * 100,
                result.score,
                total_cuts,
                result.layout.coverage_ratio * 100,
                waste_pct,
            )

        # ------------------------------------------------------------------
        # SELECT THE BEST RESULT.
        #
        # IMPORTANT:
        #
        # Coverage is now the PRIMARY quality criterion.
        #
        # Therefore:
        #
        #   40% -> 84.9%
        #   50% -> 73.7%
        #   60% -> 83.0%
        #
        # 40% will win.
        #
        # A layout with fewer cuts can NEVER beat a layout with higher
        # coverage simply because it has fewer cuts.
        # ------------------------------------------------------------------

        best = max(
            self.all_results,
            key=self._deliverable_key,
        )

        logger.info(
            "Best: scale=%.0f%%  coverage=%.1f%%  score=%.4f",
            best.scale_factor * 100,
            best.layout.coverage_ratio * 100,
            best.score,
        )

        return best

    # ----------------------------------------------------------------------
    def _deliverable_key(self, result: FitnessResult):
        """
        Rank scale results primarily by coverage.

        Selection order:

            1. Valid geometry
            2. Highest coverage
            3. Highest fitness score if coverage is equal
            4. Lowest waste if coverage and score are equal

        IMPORTANT:
            total_cuts is deliberately NOT part of the ranking.

        This ensures that a layout with higher coverage always wins over a
        layout with lower coverage, regardless of the number of cuts.
        """

        layout = result.layout

        # ------------------------------------------------------------------
        # Check geometric validity.
        #
        # A layout with overlaps or pieces outside the allowed bounds should
        # not be selected even if it reports high coverage.
        # ------------------------------------------------------------------

        valid = (
            FitnessEvaluator._overlap_area(layout)
            <= OVERLAP_TOLERANCE
            and
            FitnessEvaluator._outside_area(layout)
            <= OUTSIDE_TOLERANCE
        )

        # ------------------------------------------------------------------
        # IMPORTANT:
        #
        # Coverage is BEFORE score and waste.
        #
        # This is the key correction.
        #
        # Example:
        #
        #   Layout A:
        #       coverage = 84.9%
        #       score    = -0.167
        #       cuts     = 6
        #
        #   Layout B:
        #       coverage = 73.7%
        #       score    = -0.227
        #       cuts     = 5
        #
        # Layout A wins because:
        #
        #       84.9% > 73.7%
        #
        # Cuts are completely ignored for this decision.
        # ------------------------------------------------------------------

        return (
            1 if valid else 0,
            float(layout.coverage_ratio) if valid else 0.0,
            float(result.score) if valid else float("-inf"),
            -float(layout.total_waste_area) if valid else float("-inf"),
        )

    # ----------------------------------------------------------------------
    def _evaluate_scale(
        self,
        base_polygon: Polygon,
        scale: float,
    ) -> FitnessResult:
        """
        Evaluate one scale using the existing Phase 3 placement engine.

        No Phase 3 functionality is changed.
        """

        target = self._scale_and_centre(
            base_polygon,
            scale,
        )

        engine = GreedyPlacementEngine(
            inventory=self.inventory,
            target_polygon=target,
            bounds=self.bounds,
            **self.layout_kwargs,
        )

        layout = engine.run()

        s = self.evaluator.score(layout)

        return FitnessResult(
            scale_factor=scale,
            score=s,
            layout=layout,
            weights=self.fitness_weights,
        )

    # ----------------------------------------------------------------------
    def _scale_and_centre(
        self,
        polygon: Polygon,
        scale: float,
    ) -> Polygon:
        """
        Scale `polygon` so it occupies `scale` fraction of the environment,
        preserving aspect ratio, then translate to centre within the bounds.

        This functionality is unchanged.
        """

        minx, miny, maxx, maxy = polygon.bounds

        pw = maxx - minx
        ph = maxy - miny

        if pw == 0 or ph == 0:
            return polygon

        target_w = self.bounds.width * scale
        target_h = self.bounds.height * scale

        factor = min(
            target_w / pw,
            target_h / ph,
        )

        scaled = affinity.scale(
            polygon,
            xfact=factor,
            yfact=factor,
            origin="centroid",
        )

        s_minx, s_miny, s_maxx, s_maxy = scaled.bounds

        tx = (
            (self.bounds.width - (s_maxx - s_minx)) / 2
            - s_minx
        )

        ty = (
            (self.bounds.height - (s_maxy - s_miny)) / 2
            - s_miny
        )

        return _as_valid(
            affinity.translate(
                scaled,
                xoff=tx,
                yoff=ty,
            )
        )