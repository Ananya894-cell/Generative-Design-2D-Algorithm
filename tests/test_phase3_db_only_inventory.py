from shapely.geometry import Polygon

from models import EnvironmentBounds, InventoryPiece
from phase3_layout import (
    FULL_FIT_MAX_OUTSIDE_RATIO,
    NEAR_FIT_MAX_OUTSIDE_RATIO,
    GreedyPlacementEngine,
)


def test_visual_source_rejects_synthetic_fallback_when_inventory_is_db_only():
    target = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
    bounds = EnvironmentBounds(width=200, height=200)
    kept = Polygon([(20, 20), (60, 20), (60, 60), (20, 60)])
    inventory = [
        InventoryPiece(
            piece_id="db_piece_1",
            polygon=Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
            material="scrap_wms",
        )
    ]

    engine = GreedyPlacementEngine(
        inventory=inventory,
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=1,
        rotation_candidates=[0],
        placement_mode="cut_near_fit",
    )

    result = engine._select_cut_geometry_visual_source(
        kept=kept,
        used_source_ids=set(),
        preferred_piece_id="db_piece_1",
    )

    assert result is None


def test_near_fit_and_full_fit_waste_limits_are_tight():
    assert NEAR_FIT_MAX_OUTSIDE_RATIO == 0.10
    assert FULL_FIT_MAX_OUTSIDE_RATIO == 0.01


def test_near_fit_rejects_oversized_scrap():
    target = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    piece = InventoryPiece(
        piece_id="oversized",
        polygon=Polygon([(0, 0), (20, 0), (20, 20), (0, 20)]),
        material="scrap_wms",
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=EnvironmentBounds(width=100, height=100),
        n_structural_zones=1,
        rotation_candidates=[0],
        placement_mode="cut_near_fit",
    )

    assert engine._try_placement(piece, target, 5, 5, 0) is None


def test_completely_fit_mode_enables_whole_piece_placement():
    target = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    piece = InventoryPiece(
        piece_id="whole",
        polygon=Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
        material="scrap_wms",
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=EnvironmentBounds(width=100, height=100),
        n_structural_zones=1,
        rotation_candidates=[0],
        placement_mode="fit_boundary",
        no_cut=True,
    )

    assert engine.no_cut is True
