from shapely.geometry import Polygon

from geometry_utils import _as_valid
from models import EnvironmentBounds, InventoryPiece, Layout, PlacedPiece
from phase3_layout import GreedyPlacementEngine


def test_puzzle_fit_allows_edge_touching_placement():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)

    piece = InventoryPiece(
        piece_id="rect",
        polygon=_as_valid(Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])),
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=1,
        rotation_candidates=[0],
    )

    # This candidate sits next to an existing piece at x=50.  Touching that
    # edge is allowed; only positive-area intersection is forbidden.
    remaining = _as_valid(Polygon([(50, 0), (100, 0), (100, 100), (50, 100)]))
    cand = engine._try_placement(piece, remaining, 75, 25, 0)

    assert cand is not None
    assert cand.coverage > 0
    assert cand.dx is not None
    assert cand.dy is not None


def test_final_layout_is_inside_target_and_has_no_area_overlap():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)
    pieces = [
        InventoryPiece(
            piece_id=f"piece-{i}",
            polygon=_as_valid(Polygon([(0, 0), (70, 0), (70, 70), (0, 70)])),
        )
        for i in range(4)
    ]
    engine = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=2,
        rotation_candidates=[0, 90],
        min_remaining_area=1.0,
    )

    layout = engine.run()
    kept = [p.intersection_with_target for p in layout.placed_pieces]

    assert kept
    assert all(poly.difference(target).area <= 1e-6 for poly in kept)
    for i, first in enumerate(kept):
        for second in kept[i + 1:]:
            assert first.intersection(second).area <= 1e-6


def test_local_search_offsets_stay_compact():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)
    piece = InventoryPiece(
        piece_id="rect",
        polygon=_as_valid(Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])),
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=1,
        rotation_candidates=[0],
    )

    offsets = engine._build_search_offsets(piece_size=50.0, step=20.0, refine=False)
    refined = engine._build_search_offsets(piece_size=50.0, step=20.0, refine=True)

    assert len(offsets) == 9
    assert len(refined) == 9
    assert (0, 0) in offsets
    assert all(abs(dx) <= 20.0 for dx, _ in offsets)


def test_complete_fit_cut_pieces_are_disjoint_and_inside_target():
    """Complete-fit may cut, but its visible kept pieces must never overlap."""
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    pieces = [
        InventoryPiece(
            piece_id=f"scrap-{i}",
            polygon=_as_valid(Polygon([(0, 0), (55, 0), (55, 55), (0, 55)])),
        )
        for i in range(5)
    ]
    layout = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=EnvironmentBounds(width=150, height=150),
        rotation_candidates=[0, 90],
        placement_mode="fit_boundary",
        min_remaining_area=1.0,
    ).run()

    assert layout.placed_pieces
    for i, first in enumerate(layout.placed_pieces):
        assert target.covers(first.transformed_polygon)
        assert first.waste_area == 0
        for second in layout.placed_pieces[i + 1:]:
            assert first.transformed_polygon.intersection(second.transformed_polygon).area <= 1e-6


def test_near_fit_final_cleanup_rejects_overlapping_raw_scraps():
    """Near-fit source scraps must not overlap even outside the kept target area."""
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    first_source = _as_valid(Polygon([(0, 0), (70, 0), (70, 70), (0, 70)]))
    second_source = _as_valid(Polygon([(40, 0), (110, 0), (110, 70), (40, 70)]))
    first = PlacedPiece(
        InventoryPiece("first", first_source), (0, 0), 0,
        first_source, _as_valid(Polygon([(0, 0), (40, 0), (40, 70), (0, 70)])), None,
    )
    second = PlacedPiece(
        InventoryPiece("second", second_source), (0, 0), 0,
        second_source, _as_valid(Polygon([(40, 0), (100, 0), (100, 70), (40, 70)])), None,
    )
    engine = GreedyPlacementEngine(
        inventory=[first.piece, second.piece], target_polygon=target,
        bounds=EnvironmentBounds(width=150, height=150),
        placement_mode="cut_near_fit",
    )
    cleaned = engine._enforce_no_overlap(Layout(
        placed_pieces=[first, second], target_polygon=target, remaining_target=target,
    ))
    assert len(cleaned.placed_pieces) == 1


def test_complete_fit_places_corner_scraps_without_cutting():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    pieces = [
        InventoryPiece(
            piece_id=f"square-{i}",
            polygon=_as_valid(Polygon([(0, 0), (49.8, 0), (49.8, 49.8), (0, 49.8)])),
        )
        for i in range(4)
    ]

    layout = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=EnvironmentBounds(width=150, height=150),
        rotation_candidates=[0],
        placement_mode="fit_boundary",
    ).run()

    assert layout.placement_mode == "fit_boundary"
    assert len(layout.placed_pieces) == 4
    assert layout.coverage_ratio > 0.98
    assert layout.total_cuts == 0
    assert layout.total_waste_area == 0
    for i, first in enumerate(layout.placed_pieces):
        assert target.covers(first.transformed_polygon)
        assert abs(first.transformed_polygon.area - first.piece.area) <= 1e-6
        for second in layout.placed_pieces[i + 1:]:
            assert first.transformed_polygon.intersection(second.transformed_polygon).area <= 1e-6


def test_complete_fit_allows_scraps_to_touch_without_overlapping():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    pieces = [
        InventoryPiece(
            piece_id=f"half-{i}",
            polygon=_as_valid(Polygon([(0, 0), (50, 0), (50, 100), (0, 100)])),
        )
        for i in range(2)
    ]

    layout = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=EnvironmentBounds(width=150, height=150),
        rotation_candidates=[0],
        placement_mode="fit_boundary",
    ).run()

    assert len(layout.placed_pieces) == 2
    first, second = layout.placed_pieces
    assert first.transformed_polygon.distance(second.transformed_polygon) <= 1e-6
    assert first.transformed_polygon.intersection(second.transformed_polygon).area <= 1e-6
    assert layout.coverage_ratio == 1.0


def test_complete_fit_search_continues_beyond_eight_scraps():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    pieces = [
        InventoryPiece(
            piece_id=f"square-{i}",
            polygon=_as_valid(Polygon([(0, 0), (32.9, 0), (32.9, 32.9), (0, 32.9)])),
        )
        for i in range(9)
    ]

    layout = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=EnvironmentBounds(width=150, height=150),
        rotation_candidates=[0],
        placement_mode="fit_boundary",
    ).run()

    assert len(layout.placed_pieces) == 9
    assert layout.coverage_ratio > 0.96
    assert layout.total_cuts == 0
    assert layout.total_waste_area == 0


def test_complete_fit_uses_generic_concave_target_geometry():
    target = _as_valid(
        Polygon([(0, 0), (100, 0), (100, 35), (35, 35), (35, 100), (0, 100)])
    )
    pieces = [
        InventoryPiece(
            piece_id=f"rect-{i}",
            polygon=_as_valid(Polygon([(0, 0), (28, 0), (28, 20), (0, 20)])),
        )
        for i in range(12)
    ]

    layout = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=EnvironmentBounds(width=120, height=120),
        rotation_candidates=[0, 45, 90, 135],
        placement_mode="fit_boundary",
    ).run()

    assert len(layout.placed_pieces) > 1
    assert layout.coverage_ratio > 0.70
    assert layout.total_cuts == 0
    assert layout.total_waste_area == 0
    for i, first in enumerate(layout.placed_pieces):
        assert target.covers(first.transformed_polygon)
        for second in layout.placed_pieces[i + 1:]:
            assert first.transformed_polygon.intersection(second.transformed_polygon).area <= 1e-6
